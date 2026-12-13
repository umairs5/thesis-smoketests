"""Position hooks for Qwen2.5-VL (transformers 4.57.6; see CLAUDE.md § D2 internals).

`position_hooks(model, vit=..., llm=...)` temporarily replaces, on this model instance only,
- the vision tower's `rot_pos_emb` (ViT 2-D RoPE), computing freqs = outer(pos, inv_freq)
  directly so continuous positions work (identical to the stock table for integer pos);
- `model.model.get_rope_index` (LLM M-RoPE ids), overwriting only the image tokens' h/w ids
  in a float tensor. Text ids and rope_deltas stay the stock ones (decision 2026-12-13: the
  operator changes intra-image geometry only).
Token order, window_index logic and everything else are untouched. Pass None to leave a
component stock. Supports batches where every sample holds exactly one image.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator, Literal

import torch
from torch import Tensor

from src.lcpf.positions import FieldFn, default_field, mirror_w_field

Mode = Literal["default", "mirror_w", "lcpf"]


def _vision(model: Any) -> Any:
    return model.model.visual


def _check_single_images(grid_thw: Tensor) -> None:
    if grid_thw is None or grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError(f"expected image_grid_thw of shape (n, 3), got {None if grid_thw is None else tuple(grid_thw.shape)}")
    if torch.any(grid_thw[:, 0] != 1):
        raise ValueError("position hooks support still images only (t = 1)")


def vit_rotary_freqs(grid_thw: Tensor, field_fn: FieldFn, inv_freq: Tensor, merge: int) -> Tensor:
    """Replacement for rot_pos_emb: per-patch freqs in the stock token order (2x2 merge blocks)."""
    _check_single_images(grid_thw)
    pos_list = []
    for _, gh, gw in grid_thw.tolist():
        vit = torch.as_tensor(field_fn(gh, gw).vit, dtype=torch.float32, device=inv_freq.device)
        vit = vit.reshape(gh // merge, merge, gw // merge, merge, 2).permute(0, 2, 1, 3, 4).reshape(-1, 2)
        pos_list.append(vit)
    pos = torch.cat(pos_list, dim=0)
    return torch.cat([torch.outer(pos[:, 0], inv_freq), torch.outer(pos[:, 1], inv_freq)], dim=-1)


def overwrite_image_rope_ids(
    position_ids: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    grid_thw: Tensor,
    field_fn: FieldFn,
    image_token_id: int,
    merge: int,
) -> Tensor:
    """Float copy of stock M-RoPE ids with each image's (h, w) ids replaced by the field's LLM ids.

    The image's offset is its stock temporal id (t index is 0 for images), so text ids are unchanged.
    """
    _check_single_images(grid_thw)
    if grid_thw.shape[0] != input_ids.shape[0]:
        raise ValueError(f"{grid_thw.shape[0]} images for {input_ids.shape[0]} samples; need exactly one image per sample")
    out = position_ids.to(torch.float32).clone()
    for b in range(input_ids.shape[0]):
        _, gh, gw = grid_thw[b].tolist()
        is_image = input_ids[b] == image_token_id
        if attention_mask is not None:
            is_image &= attention_mask[b].bool()
        idx = torch.nonzero(is_image).squeeze(1)
        n = (gh // merge) * (gw // merge)
        if idx.numel() != n:
            raise ValueError(f"sample {b}: {idx.numel()} image tokens, grid needs {n}")
        offset = out[0, b, idx[0]]
        llm = torch.as_tensor(field_fn(gh, gw).llm, dtype=torch.float32, device=out.device).reshape(-1, 2)
        out[1, b, idx] = offset + llm[:, 0]
        out[2, b, idx] = offset + llm[:, 1]
    return out


@contextmanager
def position_hooks(model: Any, vit: FieldFn | None = None, llm: FieldFn | None = None) -> Iterator[None]:
    """Patch ViT and/or LLM positions on `model` (a Qwen2_5_VLForConditionalGeneration) for the block."""
    visual = _vision(model)
    inner = model.model
    merge = int(visual.spatial_merge_size)
    image_token_id = int(model.config.image_token_id)
    stock_rope_index: Callable = inner.get_rope_index
    patched: list[tuple[Any, str]] = []

    if vit is not None:
        def rot_pos_emb(grid_thw: Tensor) -> Tensor:
            return vit_rotary_freqs(grid_thw, vit, visual.rotary_pos_emb.inv_freq, merge)

        visual.rot_pos_emb = rot_pos_emb
        patched.append((visual, "rot_pos_emb"))

    if llm is not None:
        def get_rope_index(input_ids=None, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None, attention_mask=None):
            position_ids, deltas = stock_rope_index(
                input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts=second_per_grid_ts, attention_mask=attention_mask
            )
            if video_grid_thw is not None:
                raise ValueError("position hooks do not support video inputs")
            if image_grid_thw is None or input_ids is None:
                return position_ids, deltas  # text-only call: nothing to change
            return (
                overwrite_image_rope_ids(position_ids, input_ids, attention_mask, image_grid_thw, llm, image_token_id, merge),
                deltas,
            )

        inner.get_rope_index = get_rope_index
        patched.append((inner, "get_rope_index"))
    try:
        yield
    finally:
        for obj, name in patched:
            delattr(obj, name)  # removes the instance attribute; the class method is visible again
        inner.rope_deltas = None  # never reuse deltas cached under a different position mode


def mode_fields(
    mode: Mode,
    target: Literal["vit", "llm", "both"] = "both",
    lcpf: FieldFn | None = None,
) -> dict[str, FieldFn | None]:
    """Keyword arguments for position_hooks for the spec's modes.

    default: stock positions through the patched code paths (identity check);
    mirror_w: w -> gw − 1 − w on `target`; lcpf: the given LCPF field on `target`
    (target='vit' is the spec's vit_only flag).
    """
    field = {"default": default_field, "mirror_w": mirror_w_field, "lcpf": lcpf}[mode]
    if field is None:
        raise ValueError("mode 'lcpf' needs an lcpf field function")
    return {"vit": field if target in ("vit", "both") else None, "llm": field if target in ("llm", "both") else None}
