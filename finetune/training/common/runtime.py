"""共用的 LoRA 初始化、训练配置和优化器更新。"""

import json
import math
import os
import time
from pathlib import Path

import torch

from finetune.core.model import attach_lora, model_load

from .batching import EFFECTIVE, SEED

DEVICE = torch.device("cuda:0")
GIB = 1024**3
LR = 8e-5


def log(**fields):
    print(json.dumps(dict(time=time.strftime("%F %T"), **fields)), flush=True)


def memory():
    return dict(
        peak_gib=round(torch.cuda.max_memory_allocated() / GIB, 3),
        reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 3),
    )


def setup(*, backend="auto"):
    from finetune.core.backend import select_backend

    selected = select_backend(backend, DEVICE)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model, params, count = attach_lora(model_load(Path(os.environ["BASE"]), DEVICE))
    model._lora_backend = selected
    log(base=count, trainable=sum(p.numel() for p in params), gpu=torch.cuda.get_device_name())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    return model, params, opt


def training_config(ds, plan, limits):
    warm = max(1, math.ceil(len(plan) * 0.05))
    return dict(
        data=ds.meta,
        steps=len(plan),
        effective_batch=EFFECTIVE,
        seed=SEED,
        lr=LR,
        warmup_steps=warm,
        epochs=1,
        rank=16,
        alpha=32,
        dropout=0.05,
        weight_decay=0.01,
        base=os.environ["BASE"],
        adapter=None,
        vision_frozen=True,
        max_pixels=458752,
        prompt="concise",
        image_position="first",
        precision="bf16",
        gpu=torch.cuda.get_device_name(),
        max_length=max(s[0] for s in ds.sizes.values()),
        microbatch_caps=limits,
    )


def optimizer_step(params, opt, i, warm, total):
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    decay = max(0.20, 1 - (i - warm) / max(1, total - warm))
    lr = LR * ((i + 1) / warm if i < warm else decay)
    opt.param_groups[0]["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return norm, lr
