"""保持普通微调组的 492 个更新及学习率，额外编码 2620 份真实检索乱序视图。"""

import gc
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from finetune.core.checkpoint import RunState
from finetune.core.model import save_adapter
from finetune.training.common.batching import bucket, epoch
from finetune.training.common.dataset import HERE
from finetune.training.common.runtime import (
    DEVICE,
    log,
    memory,
    optimizer_step,
    setup,
    training_config,
)

from .audit import DIGEST, RUN, dataset
from .loss import PAIR_SEED, WEIGHTS
from .step import backward, groups, paired, prepare

OUT = RUN / "consistency"


def accumulate(ds, keys, limits, model, opt, pool):
    gpu_state, cpu_state = torch.cuda.get_rng_state(), torch.get_rng_state()
    while True:
        opt.zero_grad(set_to_none=True)
        batches = list(groups(ds, keys, limits))
        total = torch.zeros(4, device=DEVICE)
        pending = pool.submit(prepare, ds, batches[0])
        retry = False
        for i, ids in enumerate(batches):
            batch = pending.result()
            if i + 1 < len(batches):
                pending = pool.submit(prepare, ds, batches[i + 1])
            try:
                total += backward(model, batch, len(keys))
            except torch.cuda.OutOfMemoryError:
                if len(ids) == 1:
                    raise
                limits[bucket(ds.sizes[ids[0]])] = len(ids) // 2
                pending.cancel()
                retry = True
                break
        if not retry:
            return total.tolist(), [len(v) for v in batches]
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(gpu_state)
        torch.set_rng_state(cpu_state)
        log(replay=keys, limits=limits)


def train(ds, model, params, opt, *, limits=None, stop_at=None, resume=False, identity=None):
    if limits is None:
        pressure = json.loads((RUN / "pressure.json").read_bytes())
        if pressure["sha256"] != DIGEST or pressure["pair_microbatch"] != 1:
            raise ValueError("未通过一致性微调组压测")
        limits = pressure["limits"]
    plan = epoch(ds.sizes)
    expected = training_config(ds, plan, limits)
    warm = expected["warmup_steps"]
    config = json.loads((HERE / "standard/training-config.json").read_bytes())
    if expected != config:
        raise ValueError([k for k in expected if expected[k] != config.get(k)])
    config.update(
        arm="consistency",
        pair_seed=PAIR_SEED,
        paired_origin="real_top8",
        paired_rows=2620,
        views=10484,
        pair_microbatch=1,
        answer_kl=WEIGHTS[0],
        citation_kl=WEIGHTS[1],
        pair_sft_weights=[0.5, 0.5],
        direction="seeded-one-way-stop-gradient",
    )
    state = RunState(OUT, model, opt, config, plan, limits, identity=identity, resume=resume)
    state.export(save_adapter)
    if state.step >= (stop_at or len(plan)):
        log(skipped="consistency", step=state.step)
        return
    seen, paired_seen = state.seen, state.paired_seen
    with ThreadPoolExecutor(max_workers=1) as pool, (OUT / "steps.jsonl").open("a", encoding="utf-8") as out:
        for i in range(state.step, len(plan)):
            keys = plan[i]
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            values, micros = accumulate(ds, keys, limits, model, opt, pool)
            if not all(map(math.isfinite, values)) or sum(micros) != len(keys):
                raise RuntimeError((keys, values))
            norm, lr = optimizer_step(params, opt, i, warm, len(plan))
            seen += len(keys)
            count = sum(paired(ds, k) for k in keys)
            paired_seen += count
            record = dict(
                step=i + 1,
                total=len(plan),
                seen=seen,
                paired_seen=paired_seen,
                views=seen + paired_seen,
                pairs=count,
                microbatches=micros,
                lr=lr,
                loss=values[0] / len(keys),
                sft=values[1] / len(keys),
                answer_kl=values[2] / count if count else None,
                citation_kl=values[3] / count if count else None,
                grad_norm=norm.item(),
                seconds=round(time.monotonic() - start, 2),
                **memory(),
            )
            print(json.dumps(record), file=out, flush=True)
            log(**record)
            state.commit(i + 1, seen, paired_seen)
            if i + 1 == stop_at:
                state.export(save_adapter)
                return
            if (i + 1) % 50 == 0:
                state.export(save_adapter)
    if (seen, paired_seen) != (7864, 2620):
        raise RuntimeError((seen, paired_seen))
    state.export(save_adapter)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.935)
    train(dataset(), *setup())
