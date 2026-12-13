"""Hooks on a tiny random Qwen2.5-VL built from the pinned transformers classes (CPU, no download)."""

import math

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")  # pinned in requirements-dev.txt

from src.lcpf.lens import EquidistantFisheye  # noqa: E402
from src.lcpf.positions import default_field, lcpf_field_fn  # noqa: E402
from src.lcpf.qwen_hooks import mode_fields, overwrite_image_rope_ids, position_hooks, vit_rotary_freqs  # noqa: E402
from tests.qwen_tiny import GH, GW, IMAGE, VEND, VSTART, tiny_model  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return tiny_model()


def inputs(pad_left: int = 0):
    torch.manual_seed(1)
    n_img = GH * GW // 4
    ids = [0] * pad_left + [10, 11, VSTART] + [IMAGE] * n_img + [VEND, 12, 13]
    mask = [0] * pad_left + [1] * (len(ids) - pad_left)
    return {
        "input_ids": torch.tensor([ids]),
        "attention_mask": torch.tensor([mask]),
        "pixel_values": torch.randn(GH * GW, 3 * 2 * 14 * 14),
        "image_grid_thw": torch.tensor([[1, GH, GW]]),
    }


def logits(model, batch):
    with torch.no_grad():
        return model(**batch).logits


def test_default_hooks_give_identical_logits(model):
    batch = inputs()
    stock = logits(model, batch)
    with position_hooks(model, **mode_fields("default")):
        hooked = logits(model, batch)
    assert torch.equal(stock, hooked)


def test_vit_freqs_default_bitwise_equal_stock_table(model):
    visual = model.model.visual
    grid = torch.tensor([[1, GH, GW]])
    stock = visual.rot_pos_emb(grid)
    ours = vit_rotary_freqs(grid, default_field, visual.rotary_pos_emb.inv_freq, 2)
    assert torch.equal(stock, ours)


@pytest.mark.parametrize("target", ["vit", "llm"])
def test_mirror_changes_logits_and_hooks_are_removed(model, target):
    batch = inputs()
    stock = logits(model, batch)
    with position_hooks(model, **mode_fields("mirror_w", target)):
        mirrored = logits(model, batch)
    assert not torch.allclose(stock, mirrored)
    assert "rot_pos_emb" not in vars(model.model.visual) and "get_rope_index" not in vars(model.model)
    assert torch.equal(logits(model, batch), stock)


def test_lcpf_float_positions_flow_through_and_k_infinity_matches_stock(model):
    batch = inputs()
    stock = logits(model, batch)
    lens = EquidistantFisheye.from_size(GW * 14, GH * 14, 80.0)
    with position_hooks(model, **mode_fields("lcpf", "both", lcpf_field_fn(lens, (GW * 14, GH * 14), 2.0))):
        out = logits(model, batch)
    assert torch.isfinite(out).all() and not torch.allclose(out, stock)
    with position_hooks(model, **mode_fields("lcpf", "both", lcpf_field_fn(lens, (GW * 14, GH * 14), math.inf))):
        same = logits(model, batch)
    assert torch.equal(same, stock)  # k = ∞ is bit-identical to the stock model


def test_llm_positions_are_float_and_text_ids_unchanged(model):
    batch = inputs(pad_left=3)
    stock_ids, stock_delta = model.model.get_rope_index(
        batch["input_ids"], batch["image_grid_thw"], None, attention_mask=batch["attention_mask"]
    )
    lens = EquidistantFisheye.from_size(GW * 14, GH * 14, 80.0)
    with position_hooks(model, llm=lcpf_field_fn(lens, (GW * 14, GH * 14), 1.5)):
        ids, delta = model.model.get_rope_index(
            batch["input_ids"], batch["image_grid_thw"], None, attention_mask=batch["attention_mask"]
        )
    assert ids.dtype == torch.float32 and torch.equal(delta, stock_delta)
    is_image = batch["input_ids"][0] == IMAGE
    assert torch.equal(ids[:, 0, ~is_image], stock_ids[:, 0, ~is_image].float())  # text + padding unchanged
    assert torch.equal(ids[0, 0, is_image], stock_ids[0, 0, is_image].float())  # temporal id unchanged
    assert not torch.equal(ids[1:, 0, is_image], stock_ids[1:, 0, is_image].float())
    assert (ids[1:, 0, is_image] != ids[1:, 0, is_image].round()).any()  # genuinely fractional


def test_generate_runs_with_hooks_and_uses_patched_rope_index(model):
    batch = inputs()
    calls = []
    lens = EquidistantFisheye.from_size(GW * 14, GH * 14, 80.0)
    field = lcpf_field_fn(lens, (GW * 14, GH * 14), 1.1)

    def counting(gh, gw):
        calls.append((gh, gw))
        return field(gh, gw)

    with position_hooks(model, vit=counting, llm=counting):
        out = model.generate(**batch, max_new_tokens=4, do_sample=False)
    assert out.shape[1] == batch["input_ids"].shape[1] + 4
    assert calls.count((GH, GW)) >= 2  # ViT once + LLM prefill
    assert model.model.rope_deltas is None  # reset on exit


def test_overwrite_rejects_mismatched_token_count(model):
    batch = inputs()
    ids, _ = model.model.get_rope_index(batch["input_ids"], batch["image_grid_thw"], None)
    with pytest.raises(ValueError):
        overwrite_image_rope_ids(ids, batch["input_ids"], None, torch.tensor([[1, GH, GW + 2]]), default_field, IMAGE, 2)
    with pytest.raises(ValueError):
        mode_fields("lcpf")
    assert np.isfinite(default_field(GH, GW).vit).all()
