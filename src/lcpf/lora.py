"""LoRA probe for D2 (notebook 06): with light adaptation, do LCPF positions beat default and FishRoPE positions?

Every arm starts from the same frozen base model and the same adapter initialisation, trains on the same
fisheye-warped COCO caption samples in the same order with the same hyperparameters, and differs only in
the position field (applied during training and evaluation alike).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable

import torch

from src.common.io import load_json, save_json
from src.lcpf.qwen_hooks import position_hooks

LORA_TARGETS = ("qkv", "q_proj", "v_proj")  # ViT fused qkv (where positions act) + LLM q/v

Example = tuple[dict[str, torch.Tensor], dict[str, Any]]  # (model inputs with labels, position_hooks kwargs)


@dataclass(frozen=True)
class TrainConfig:
    n_samples: int
    prompt: str
    rank: int
    alpha: int
    dropout: float
    lr: float
    warmup_frac: float
    grad_accum: int
    max_grad_norm: float
    checkpoint_every: int  # examples; must be a multiple of grad_accum

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        if set(cfg) != names:
            raise ValueError(f"train config keys {sorted(cfg)} != {sorted(names)}")
        out = cls(**cfg)
        if out.checkpoint_every % out.grad_accum:
            raise ValueError("checkpoint_every must be a multiple of grad_accum")
        if min(out.n_samples, out.rank, out.grad_accum, out.checkpoint_every) < 1 or not 0 <= out.warmup_frac < 1:
            raise ValueError(f"invalid train config {cfg}")
        return out


def add_lora(model: Any, cfg: TrainConfig, seed: int) -> Any:
    """Wrap `model` with LoRA adapters (identical init for a given seed) and gradient checkpointing."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    peft_model = get_peft_model(
        model, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=list(LORA_TARGETS), bias="none")
    )
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return peft_model


def hook_target(model: Any) -> Any:
    """The Qwen2_5_VLForConditionalGeneration whose modules position_hooks patches (unwraps peft)."""
    return model.base_model.model if hasattr(model, "peft_config") else model


def training_inputs(processor: Any, image: Any, prompt: str, answer: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Chat-formatted image + prompt + answer, with labels on the answer tokens only."""
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    full = user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    prompt_ids = processor(text=[processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)],
                           images=[image], return_tensors="pt")["input_ids"]
    batch = processor(text=[processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)],
                      images=[image], return_tensors="pt")
    n = prompt_ids.shape[1]
    if batch["input_ids"].shape[1] <= n or not torch.equal(batch["input_ids"][:, :n], prompt_ids):
        raise ValueError("prompt tokens are not a prefix of prompt + answer tokens; cannot mask the labels")
    labels = batch["input_ids"].clone()
    labels[:, :n] = -100
    return {**{k: v.to(device) for k, v in batch.items()}, "labels": labels.to(device)}


def warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """LR multiplier: linear warmup to 1, then cosine decay to 0 at total_steps."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return factor


def train_lora(
    model: Any,
    make_example: Callable[[int], Example],
    cfg: TrainConfig,
    ckpt_dir: Path,
    log: Callable[[str], None] = print,
) -> list[float]:
    """One pass over examples 0..n_samples−1 (batch 1, gradient accumulation), resumable.

    Saves adapter + optimizer + scheduler every `checkpoint_every` examples and the final adapter as
    adapter_final.pt; if that exists, loads it and returns the logged losses. Returns the mean loss per
    optimizer step. (A resumed run restores data position and optimizer state, not the dropout RNG.)
    """
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final, state_path, loss_path = ckpt_dir / "adapter_final.pt", ckpt_dir / "state.pt", ckpt_dir / "losses.json"
    if final.exists():
        set_peft_model_state_dict(model, torch.load(final, map_location="cpu"))
        model.eval()
        return load_json(loss_path)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters (add_lora first)")
    total = math.ceil(cfg.n_samples / cfg.grad_accum)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, max(1, round(cfg.warmup_frac * total))))
    start, losses = 0, []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start, losses = state["next_example"], state["losses"]
        log(f"resuming at example {start}/{cfg.n_samples}")
    hooked = hook_target(model)
    model.train()
    opt.zero_grad(set_to_none=True)
    running = 0.0
    for i in range(start, cfg.n_samples):
        inputs, hooks = make_example(i)
        with position_hooks(hooked, **hooks):
            loss = model(**inputs).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at example {i}")
        (loss / cfg.grad_accum).backward()
        running += float(loss.detach())
        last = i == cfg.n_samples - 1
        if (i + 1) % cfg.grad_accum == 0 or last:
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(running / ((i % cfg.grad_accum) + 1))
            running = 0.0
            if (i + 1) % cfg.checkpoint_every == 0 and not last:
                tmp = state_path.with_name(state_path.name + ".tmp")
                torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "next_example": i + 1, "losses": losses}, tmp)
                tmp.replace(state_path)
                log(f"  example {i + 1}/{cfg.n_samples}, loss (last step) {losses[-1]:.4f}")
    tmp = final.with_name(final.name + ".tmp")
    torch.save(get_peft_model_state_dict(model), tmp)
    tmp.replace(final)
    save_json(loss_path, losses)
    state_path.unlink(missing_ok=True)
    model.eval()
    return losses
