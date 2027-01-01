"""普通微调：梯度累积、预取和显存不足重试。"""

import gc
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from finetune.core.checkpoint import RunState
from finetune.core.model import save_adapter
from finetune.training.common.batching import (
    bucket,
    epoch,
    forward,
    parts,
)
from finetune.training.common.dataset import HERE, Dataset
from finetune.training.common.runtime import (
    DEVICE,
    log,
    memory,
    optimizer_step,
    setup,
    training_config,
)

OUT = HERE / "standard"


def accumulate(ds, keys, limits, m, opt, executor, prepared):
    rng = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()
    while True:
        opt.zero_grad(set_to_none=True)
        sub = list(parts(keys, ds.sizes, limits))
        futures = [executor.submit(ds.batch, ids) for ids in sub] if prepared is None else prepared
        prepared = None
        total = torch.zeros((), device=DEVICE)
        retry = None
        for ids, future in zip(sub, futures, strict=True):
            loss = None
            try:
                loss = forward(m, future.result(), DEVICE).sum()
                total += loss.detach()
                (loss / len(keys)).backward()
                del loss
            except torch.cuda.OutOfMemoryError:
                del loss
                if len(ids) == 1:
                    raise
                retry = (bucket(ds.sizes[ids[0]]), len(ids) // 2)
                break
        if retry is None:
            return total.item() / len(keys), [len(ids) for ids in sub]
        for fut in futures:
            fut.cancel()
        opt.zero_grad(set_to_none=True)
        limits[retry[0]] = retry[1]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(rng)
        torch.set_rng_state(cpu)
        log(replay=keys, limits=limits)


def train(ds, m, params, opt, *, limits=None, stop_at=None, resume=False, identity=None):
    plan = epoch(ds.sizes)
    if ds.meta["preview"]:
        raise ValueError("不能使用预览数据训练")
    if limits is None:
        pressure = json.loads((HERE / "pressure.json").read_bytes())
        if pressure["sha256"] != ds.meta["sha256"]:
            raise ValueError("数据与压测指纹不一致")
        limits = pressure["limits"]
    config = training_config(ds, plan, limits)
    warm = config["warmup_steps"]
    state = RunState(OUT, m, opt, config, plan, limits, identity=identity, resume=resume)
    state.export(save_adapter)
    if state.step >= (stop_at or len(plan)):
        log(skipped="standard", step=state.step)
        return
    log(steps=len(plan), limits=limits, rows=len(ds.rows))
    seen = state.seen
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        (OUT / "steps.jsonl").open("a", encoding="utf-8") as out,
    ):

        def prepare(keys):
            return [executor.submit(ds.batch, ids) for ids in parts(keys, ds.sizes, limits)]

        pending = prepare(plan[state.step])
        for i in range(state.step, len(plan)):
            keys = plan[i]
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            mean, micros = accumulate(ds, keys, limits, m, opt, executor, pending)
            pending = prepare(plan[i + 1]) if i + 1 < len(plan) and i + 1 != stop_at else None
            if not math.isfinite(mean) or sum(micros) != len(keys):
                raise RuntimeError((mean, keys, micros))
            norm, lr = optimizer_step(params, opt, i, warm, len(plan))
            seen += len(keys)
            record = dict(
                step=i + 1,
                total=len(plan),
                seen=seen,
                microbatches=micros,
                loss=mean,
                lr=lr,
                grad_norm=norm.item(),
                seconds=round(time.monotonic() - start, 2),
                **memory(),
            )
            print(json.dumps(record), file=out, flush=True)
            log(**record)
            state.commit(i + 1, seen)
            if i + 1 == stop_at:
                state.export(save_adapter)
                return
            if (i + 1) % 50 == 0:
                state.export(save_adapter)
    if seen != len(ds.rows):
        raise RuntimeError(seen)
    state.export(save_adapter)


if __name__ == "__main__":
    command = sys.argv[1]
    if command not in ("smoke", "probe", "train"):
        raise ValueError(command)
    if command == "smoke":
        torch.cuda.set_per_process_memory_fraction(0.52)
    else:
        torch.cuda.set_per_process_memory_fraction(0.935)
    dataset = Dataset("preview" if command == "smoke" else "samples")
    model, weights, optimizer = setup()
    if command == "train":
        train(dataset, model, weights, optimizer)
    else:
        from .probe import probe

        probe(dataset, model, weights, optimizer, command == "smoke")
