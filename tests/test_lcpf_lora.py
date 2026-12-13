import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("peft")

from src.lcpf.lora import TrainConfig, add_lora, hook_target, train_lora, training_inputs, warmup_cosine  # noqa: E402
from src.lcpf.qwen_hooks import mode_fields  # noqa: E402
from tests.qwen_tiny import FakeTrainProcessor, tiny_model  # noqa: E402

CPU = torch.device("cpu")


def cfg(**kw) -> TrainConfig:
    base = {"n_samples": 8, "prompt": "Describe.", "rank": 4, "alpha": 8, "dropout": 0.0, "lr": 5e-3,
            "warmup_frac": 0.1, "grad_accum": 2, "max_grad_norm": 1.0, "checkpoint_every": 4}
    return TrainConfig.from_config({**base, **kw})


def image(seed: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (40, 60, 3), dtype=np.uint8))


def test_train_config_validation():
    assert cfg().grad_accum == 2
    with pytest.raises(ValueError):
        cfg(checkpoint_every=3)
    with pytest.raises(ValueError):
        TrainConfig.from_config({"n_samples": 8})
    with pytest.raises(ValueError):
        cfg(warmup_frac=1.0)


def test_training_inputs_mask_the_prompt():
    proc = FakeTrainProcessor()
    inputs = training_inputs(proc, image(0), "Describe.", "a cat", CPU)
    labels, ids = inputs["labels"][0], inputs["input_ids"][0]
    n_answer = int((labels != -100).sum())
    assert n_answer == len("a cat")  # answer tokens only
    assert torch.equal(labels[-n_answer:], ids[-n_answer:])
    assert set(inputs) >= {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "labels"}


def test_warmup_cosine():
    f = warmup_cosine(total_steps=10, warmup_steps=2)
    assert f(0) == 0.5 and f(1) == 1.0 and f(2) == pytest.approx(1.0) and f(10) == pytest.approx(0.0)
    assert f(6) == pytest.approx(0.5)


def make_examples(proc, hooks_kwargs):
    examples = [training_inputs(proc, image(i % 2), "Describe.", "a cat" if i % 2 else "a dog", CPU) for i in range(8)]
    return lambda i: (examples[i], hooks_kwargs)


def test_train_lora_learns_and_hooks_reach_training(tmp_path):
    proc = FakeTrainProcessor()
    model = add_lora(tiny_model(), cfg(), seed=0)
    assert hook_target(model).__class__.__name__ == "Qwen2_5_VLForConditionalGeneration"
    losses = train_lora(model, make_examples(proc, mode_fields("mirror_w", "both")), cfg(n_samples=8, lr=2e-2), tmp_path / "a", lambda s: None)
    assert len(losses) == 4 and losses[-1] < losses[0] and all(np.isfinite(losses))
    assert (tmp_path / "a" / "adapter_final.pt").exists() and not (tmp_path / "a" / "state.pt").exists()
    # Positions change the training computation: same data and init, default vs mirrored positions differ.
    other = add_lora(tiny_model(), cfg(), seed=0)
    losses_default = train_lora(other, make_examples(proc, {"vit": None, "llm": None}), cfg(n_samples=8, lr=2e-2), tmp_path / "b", lambda s: None)
    assert losses_default != losses


def test_train_lora_resume_matches_uninterrupted_run(tmp_path):
    from peft import get_peft_model_state_dict

    proc = FakeTrainProcessor()
    run = make_examples(proc, {"vit": None, "llm": None})
    ref = add_lora(tiny_model(), cfg(), seed=0)
    ref_losses = train_lora(ref, run, cfg(), tmp_path / "ref", lambda s: None)

    crashing = add_lora(tiny_model(), cfg(), seed=0)

    def crash_at_6(i: int):
        if i == 6:
            raise KeyboardInterrupt("simulated disconnect")
        return run(i)

    with pytest.raises(KeyboardInterrupt):
        train_lora(crashing, crash_at_6, cfg(), tmp_path / "res", lambda s: None)
    assert (tmp_path / "res" / "state.pt").exists()  # checkpoint after example 4
    resumed = add_lora(tiny_model(), cfg(), seed=0)
    losses = train_lora(resumed, run, cfg(), tmp_path / "res", lambda s: None)
    assert losses == pytest.approx(ref_losses, rel=1e-5)
    a, b = get_peft_model_state_dict(ref), get_peft_model_state_dict(resumed)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    # A finished arm reloads its adapter instead of retraining.
    again = add_lora(tiny_model(), cfg(), seed=0)
    assert train_lora(again, lambda i: (_ for _ in ()).throw(AssertionError("retrained")), cfg(), tmp_path / "res") == losses
