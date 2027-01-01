"""Atomic, single-GPU recovery at optimizer boundaries for both LoRA runs."""

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

INTERVAL = 10


def _signature(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _random_state(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, gaussian, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(device, state):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


class RunState:
    def __init__(self, folder, model, optimizer, config, plan, limits, *, identity, resume):
        self.folder = Path(folder)
        self.model = model
        self.optimizer = optimizer
        self.params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        self.device = next(iter(self.params.values())).device
        self.limits = limits
        self.total = len(plan)
        self.signature = _signature(
            {
                "version": 1,
                "arm": self.folder.name,
                "config": config,
                "plan": plan,
                "identity": identity,
                "backend": getattr(model, "_lora_backend", None),
                "optimizer": type(optimizer).__name__,
                "device": self.device.type,
            }
        )
        self.step = self.seen = self.paired_seen = 0
        if resume:
            self._load(plan, config)
        else:
            self._create(plan, config)

    def _create(self, plan, config):
        if self.folder.exists():
            raise FileExistsError(f"已有训练输出 {self.folder}，请用 --resume 或更换 --work")
        # Publish the directory only after step zero is recoverable.
        with tempfile.TemporaryDirectory(dir=self.folder.parent) as tmp:
            staged = Path(tmp) / self.folder.name
            staged.mkdir()
            for name, value in (("training-config.json", config), ("order.json", plan)):
                (staged / name).write_text(
                    json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            (staged / "steps.jsonl").touch()
            self._save(staged)
            staged.rename(self.folder)

    def _save(self, folder):
        state = {
            "signature": self.signature,
            "step": self.step,
            "seen": self.seen,
            "paired_seen": self.paired_seen,
            "limits": self.limits,
            "weights": {name: p.detach() for name, p in self.params.items()},
            "optimizer": self.optimizer.state_dict(),
            "rng": _random_state(self.device),
            "log": (folder / "steps.jsonl").read_bytes(),
        }
        _atomic(folder / "resume.pt", lambda f: torch.save(state, f))

    def _load(self, plan, config):
        path = self.folder / "resume.pt"
        if not path.is_file():
            raise FileNotFoundError(f"{path} 不存在，仅有 Adapter 无法恢复优化器")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["signature"] != self.signature
            or json.loads((self.folder / "training-config.json").read_bytes()) != config
            or json.loads((self.folder / "order.json").read_bytes()) != plan
        ):
            raise ValueError("续训参数、底座、后端、数据或样本顺序不匹配，已保留原输出")
        step = state["step"]
        records = [json.loads(line) for line in state["log"].splitlines()]
        if (
            not 0 <= step <= self.total
            or state["seen"] != sum(map(len, plan[:step]))
            or [r["step"] for r in records] != list(range(1, step + 1))
            or (
                records
                and (
                    records[-1]["seen"] != state["seen"]
                    or records[-1].get("paired_seen", 0) != state["paired_seen"]
                )
            )
        ):
            raise ValueError("断点步数、训练日志或样本计数不匹配")
        weights = state["weights"]
        if list(weights) != list(self.params) or any(
            weights[k].shape != p.shape or weights[k].dtype != p.dtype for k, p in self.params.items()
        ):
            raise ValueError("LoRA 参数名称、顺序、形状或精度不匹配")
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(weights[name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.limits.update(state["limits"])
        self.step, self.seen, self.paired_seen = step, state["seen"], state["paired_seen"]
        _restore_rng(self.device, state["rng"])
        # The old process may have appended uncheckpointed rows or a partial line.
        log = self.folder / "steps.jsonl"
        if not log.exists() or log.read_bytes() != state["log"]:
            _atomic(log, lambda f: f.write(state["log"]))
        print(
            f"{self.folder.name} 已恢复第 {step} 步，累计 {self.seen} 条，配对 {self.paired_seen} 条",
            flush=True,
        )

    def commit(self, step, seen, paired_seen=0):
        if step % INTERVAL and step != self.total:
            return
        self.step, self.seen, self.paired_seen = step, seen, paired_seen
        self._save(self.folder)

    def export(self, save_adapter):
        # A crash between commit and export is repaired on resume.
        if not self.step:
            return
        if self.step % 50 == 0:
            self._export_once(save_adapter, f"step-{self.step:04d}")
        if self.step == self.total:
            self._export_once(save_adapter, "epoch-1")
            done = dict(steps=self.step, seen=self.seen, limits=self.limits)
            if self.folder.name == "consistency":
                done["paired_seen"] = self.paired_seen
            _atomic(self.folder / "done.json", lambda f: f.write(json.dumps(done).encode()))

    def _export_once(self, save_adapter, name):
        dest = self.folder / name
        if dest.exists():
            if not all(
                (dest / p).is_file() and (dest / p).stat().st_size
                for p in ("adapter_config.json", "adapter_model.safetensors")
            ):
                raise ValueError(f"已有 Adapter 不完整，请先移出 {dest} 后续训")
            return
        rng = _random_state(self.device)
        try:
            with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
                candidate = Path(tmp) / name
                save_adapter(self.model, candidate)
                candidate.rename(dest)
        finally:
            _restore_rng(self.device, rng)
