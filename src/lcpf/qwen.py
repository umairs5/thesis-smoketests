"""Frozen Qwen2.5-VL-3B-Instruct: loading, prompt -> inputs, greedy answers, prefill logits."""

from __future__ import annotations

from typing import Any

import torch

QWEN_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
QWEN_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"  # checked 2026-12-13
MIN_PIXELS = 256 * 28 * 28  # Qwen's recommended range; identical for every condition
MAX_PIXELS = 1280 * 28 * 28


def load_qwen(
    dtype: torch.dtype,
    device: torch.device,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    model_id: str = QWEN_MODEL,
    revision: str = QWEN_REVISION,
) -> tuple[Any, Any]:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=dtype, attn_implementation="sdpa"
    )
    model = model.to(device).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, min_pixels=min_pixels, max_pixels=max_pixels)
    return model, processor


def build_inputs(processor: Any, image: Any, prompt: str, device: torch.device) -> dict[str, torch.Tensor]:
    """One user turn: the image, then the prompt text, with the generation prompt appended."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def generate_answer(model: Any, processor: Any, inputs: dict[str, torch.Tensor], max_new_tokens: int) -> str:
    """Greedy decoding; returns only the newly generated text."""
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    new_tokens = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def prefill_logits(model: Any, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Next-token logits after the full prompt (used for the identity check)."""
    with torch.no_grad():
        return model(**inputs).logits[0, -1].float()
