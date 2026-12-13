"""A tiny random Qwen2.5-VL from the pinned transformers classes, plus a fake processor (CPU tests)."""

import numpy as np
import torch

IMAGE, VSTART, VEND = 151655, 151652, 151653
GH, GW = 8, 12  # ViT patch grid of every fake image


def tiny_model():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=56,
                           fullatt_block_indexes=[1], in_channels=3),
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=151700, max_position_embeddings=4096,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        image_token_id=IMAGE, video_token_id=151656, vision_start_token_id=VSTART, vision_end_token_id=VEND,
    )
    return Qwen2_5_VLForConditionalGeneration(cfg).eval()


class FakeProcessor:
    """Mimics the Qwen processor calls used by src.lcpf.qwen; pixels derive from the image content."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"][1]["text"]

    def __call__(self, text, images, return_tensors="pt"):
        arr = np.asarray(images[0].resize((GW * 4, GH * 4)), dtype=np.float32) / 255.0
        rng = np.random.default_rng(int(arr.sum() * 1000) % 2**32)
        pixels = torch.tensor(rng.standard_normal((GH * GW, 3 * 2 * 14 * 14)), dtype=torch.float32)
        ids = [10, 11, VSTART] + [IMAGE] * (GH * GW // 4) + [VEND] + [20 + len(text[0]) % 50, 13]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "pixel_values": pixels, "image_grid_thw": torch.tensor([[1, GH, GW]])}

    def batch_decode(self, tokens, skip_special_tokens=True):
        return ["ABCD"[int(t[0]) % 4] for t in tokens]


class FakeTrainProcessor(FakeProcessor):
    """Like FakeProcessor, but the chat template keeps the assistant turn and text is tokenized per
    character, so prompt tokens are an exact prefix of prompt + answer tokens (as with the real template)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [("U:" if m["role"] == "user" else "A:") + "".join(c.get("text", "") for c in m["content"]) for m in messages]
        return "".join(parts) + ("A:" if add_generation_prompt else "")

    def __call__(self, text, images, return_tensors="pt"):
        out = super().__call__(text, images, return_tensors)
        prefix = out["input_ids"][0, :-2].tolist()
        ids = prefix + [200 + ord(ch) % 100 for ch in text[0]]
        return {**out, "input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
