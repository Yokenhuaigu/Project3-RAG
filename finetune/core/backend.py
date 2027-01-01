"""Select Qwen3.5 linear-attention kernels before loading the training model."""

import inspect

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

# Transformers 5.15 decorates these functions and may select an installed
# extension internally. Unwrap so the torch path also works with a broken FLA.
_NATIVE = {
    name: inspect.unwrap(getattr(qwen, name))
    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    )
}


def _install(backend):
    if backend == "torch":
        for name, fn in _NATIVE.items():
            setattr(qwen, name, fn)
        return
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    qwen.torch_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule


def _check(device):
    # Exercise both forward and backward, including JIT compilation, on a
    # miniature layer. Keep head dimensions and dtype representative of Qwen.
    config = Qwen3_5TextConfig(
        hidden_size=128,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    layer = qwen.Qwen3_5GatedDeltaNet(config, 0).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 96, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    y.float().square().mean().backward()
    if not torch.isfinite(y).all() or x.grad is None or not torch.isfinite(x.grad).all():
        raise RuntimeError("线性注意力的输出或梯度无效")


def select_backend(requested="auto", device="cuda:0"):
    if requested not in ("auto", "fla", "torch"):
        raise ValueError(requested)
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("训练需要支持 BF16 的 NVIDIA GPU，请检查驱动和 CUDA 版 PyTorch")
    # Never advance the RNG used for initializing the model, LoRA or dropout.
    with torch.random.fork_rng(devices=[device.index or 0]):
        for backend in ["fla", "torch"] if requested == "auto" else [requested]:
            try:
                _install(backend)
                _check(device)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                if requested != "auto" or backend != "fla":
                    raise RuntimeError(f"{backend} 线性注意力自检失败，{exc}") from exc
                print(f"FLA 不可用，尝试原生 PyTorch。{type(exc).__name__} {exc}", flush=True)
                continue
            print(f"线性注意力后端 {backend}，BF16 前向和反向自检通过", flush=True)
            return backend
