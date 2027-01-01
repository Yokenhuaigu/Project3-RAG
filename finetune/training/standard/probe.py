"""可选的单卡显存检查。"""

import gc
import time

import torch

from finetune.core.model import dump, move
from finetune.training.common.batching import buckets, forward
from finetune.training.common.dataset import HERE
from finetune.training.common.runtime import DEVICE, log, memory


def update_input(encoded, target):
    import torch

    prompt_ids = encoded["input_ids"]
    prompt_length = prompt_ids.shape[1]
    length = target.numel()
    encoded["input_ids"] = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
    encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
    if "mm_token_type_ids" in encoded:
        mm_types = encoded["mm_token_type_ids"]
        encoded["mm_token_type_ids"] = torch.cat((mm_types, mm_types.new_zeros((1, length))), dim=1)
    return torch.arange(prompt_length - 1, prompt_length + length - 1)


def compute_loss(
    model,
    encoded,
    target,
    device,
    decisions=None,
    decision_weight=0.0,
    *,
    status_pair=None,
    status_weight=0.0,
    answerable=None,
):
    import torch.nn.functional as F

    indices = update_input(encoded, target).to(device)
    outputs = model(**move(encoded, device), use_cache=False, logits_to_keep=indices)
    logits = outputs.logits.squeeze(0)
    if logits.shape[0] != target.numel():
        raise ValueError("The decoder did not restrict logits to the assistant continuation")
    loss = F.cross_entropy(logits.float(), target.to(logits.device), reduction="none")
    mean = loss.mean()
    if decisions is not None:
        mean = (mean + decision_weight * loss[decisions.to(logits.device)].mean()) / (1 + decision_weight)
    if status_pair is not None and answerable is not None:
        index, positive, negative = status_pair
        if target[index].item() != (positive if answerable else negative):
            raise ValueError("状态词元与训练目标未对齐")
        gap = logits[index, positive].float() - logits[index, negative].float()
        signed = gap if answerable else -gap
        mean = (mean + status_weight * F.softplus(1.0 - signed)) / (1 + status_weight)
    return mean


def verify(ds, m):
    # 对照原始逐条损失，关闭 dropout，覆盖非等长多图输入和文本输入。
    m.eval()
    for image in (False, True):
        keys = sorted((k for k, s in ds.sizes.items() if bool(s[2]) == image), key=ds.sizes.get)
        ids = [keys[0], keys[12]]
        with torch.no_grad():
            actual = forward(m, ds.batch(ids), DEVICE)
            expected = torch.stack([compute_loss(m, *ds.encode(k), DEVICE) for k in ids])
        log(check=ids, batch=actual.tolist(), single=expected.tolist())
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)
    m.train()


def run_probe(ds, ids, m, params):
    batch = ds.batch(ids)
    torch.cuda.reset_peak_memory_stats()
    times = []
    # 第一遍包含各形状首次编译开销。显存取两遍的峰值，吞吐取第二遍。
    for _ in range(2):
        for p in params:
            p.grad.zero_()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = forward(m, batch, DEVICE).mean()
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.cuda.synchronize()
        times.append(time.monotonic() - t0)
    elapsed = times[-1]
    return dict(
        n=len(ids),
        first_seconds=round(times[0], 3),
        seconds=round(elapsed, 3),
        rows_s=round(len(ids) / elapsed, 4),
        loss=value.item(),
        grad_norm=norm.item(),
        max_length=batch[0]["input_ids"].shape[1],
        max_target=batch[1].shape[1],
        **memory(),
    )


def probe(ds, m, params, opt, smoke):
    verify(ds, m)
    # 以零学习率创建 Adam 状态，保留梯度内存，模拟累积过程的峰值。
    opt.param_groups[0]["lr"] = 0.0
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    shortest = sorted((k for k, s in ds.sizes.items() if s[2]), key=ds.sizes.get)[:2]
    log(warmup=run_probe(ds, shortest, m, params))
    if smoke:
        return
    limits, records = {}, []
    for group, ids in sorted(buckets(ds.sizes).items()):
        by_length = sorted(ids, key=ds.sizes.get, reverse=True)
        by_tail = max(ids, key=lambda k: ds.sizes[k][1])
        good = []
        for n in (1, 2, 4, 8, 16):
            if n > len(ids) or (n == 16 and group != "text"):
                break
            gc.collect()
            torch.cuda.empty_cache()
            selected = by_length[:n]
            if n > 1 and by_tail not in selected:
                selected[-1] = by_tail
            try:
                result = run_probe(ds, selected, m, params)
            except torch.cuda.OutOfMemoryError:
                result = dict(n=n, oom=True, **memory())
            result.update(group=group, ids=selected)
            log(pressure=result)
            records.append(result)
            if result.get("oom"):
                gc.collect()
                torch.cuda.empty_cache()
                if n == 1:
                    raise RuntimeError(f"{group} 单条样本显存不足")
                break
            if n > 1 and (result["peak_gib"] > 21.5 or result["reserved_gib"] > 22.25):
                break
            good.append(result)
            if result["peak_gib"] >= 20.5:
                break
        fastest = max(r["rows_s"] for r in good)
        best = max((r for r in good if r["rows_s"] >= 0.95 * fastest), key=lambda r: r["n"])
        limits[group] = best["n"]
        log(group=group, chosen=best["n"], rate=best["rows_s"])
    dump(HERE / "pressure.json", dict(sha256=ds.meta["sha256"], limits=limits, records=records))
