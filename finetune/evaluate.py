"""对同一批固定证据，统一评测底座与两组 LoRA 的原序和乱序表现。"""

import argparse
import gc
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.evaluation import ADAPTERS, ORDERS, shuffle
from finetune.launcher import AUTODL_WORK, BASE_FILES, REVISION
from finetune.prepare_data import DEFAULT_WORK, ROOT, digest, require

DATA = ROOT / "datasets/evaluation/retrieval"
SHUFFLE_SHA = "d8d75c5e5e17007c61be77ac0431e064bb10bc7269f479a782f87026ac7e9303"


def resolve_work(explicit):
    if explicit:
        return explicit.expanduser().resolve()
    roots = [DEFAULT_WORK] if os.name == "nt" else [DEFAULT_WORK, AUTODL_WORK]
    active = [root for root in roots if any((root / item).is_dir() for item in ("base", *ADAPTERS.values()))]
    require(len(active) < 2, "本地和 AutoDL 均发现模型，请用 --work 指定本次训练目录")
    if active:
        return active[0].resolve()
    if os.name != "nt" and AUTODL_WORK.parent.is_dir():
        return AUTODL_WORK
    return DEFAULT_WORK


def save_input(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"已有评测输入不匹配，请更换 --out 目录 {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def prepare_inputs(out):
    require(
        (DATA / "manifest.json").is_file(),
        "缺少检索数据，请运行 python scripts/download_datasets.py evaluation",
    )
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    original = DATA / "samples.jsonl"
    raw = original.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == manifest["data_sha256"] == shuffle.DIGEST,
        "原序评测文件 SHA-256 不匹配，请检查文件版本和换行符",
    )
    rows = [json.loads(line) for line in raw.splitlines()]
    orders = shuffle.permutations(rows)
    require(len(orders) == len(rows) == manifest["rows"] == 60, "题号数量错误")
    require(
        Counter(r["target"]["status"] for r in rows) == {"answerable": 50, "insufficient": 10},
        "应有 50 道可答题和 10 道不可答题",
    )
    pages = {}
    shuffled = bytearray()
    for row in rows:
        # reorder 同步校验 P1-P8、候选页顺序、引用映射及逆置换。
        other = shuffle.reorder(row, orders[row["id"]])
        for source in row["payload"]["sources"]:
            rel = Path(row["images"][source["source_id"]])
            page = (DATA / rel).resolve(strict=True)
            require(
                rel.parent == Path("pages") and page.is_relative_to(DATA.resolve()), f"页图路径异常 {rel}"
            )
            if page not in pages:
                pages[page] = digest(page)
            require(pages[page] == source["image_sha256"], f"图片与证据不匹配 {rel}")
        shuffled.extend((json.dumps(other, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    require(len(pages) == manifest["rendered_pages"] == 136, "候选页图数量错误")
    require(hashlib.sha256(shuffled).hexdigest() == SHUFFLE_SHA, "乱序结果与原实验不匹配")
    mapping = dict(
        seed=shuffle.SEED,
        original=shuffle.DIGEST,
        old_to_new=orders,
        files={"shuffle": SHUFFLE_SHA},
    )
    dest = out / "inputs"
    save_input(dest / "shuffle.jsonl", shuffled)
    save_input(dest / "mapping.json", json.dumps(mapping, indent=2).encode())
    print("校验通过，60 题、480 条候选证据、136 张页图，乱序种子", shuffle.SEED, flush=True)
    return {"original": original, "shuffled": dest / "shuffle.jsonl"}


def model_identity(base, adapters):
    for name, value in BASE_FILES.items():
        require(digest(base / name) == value, f"底座文件版本不匹配 {name}")
    weights = sorted(base.glob("*.safetensors"))
    require(weights, f"未找到 Transformers 基座权重 {base}")
    identity = {"revision": REVISION, "weights": {p.name: digest(p) for p in weights}}
    result = {"base": identity}
    for name, path in adapters.items():
        result[name] = {
            **identity,
            "adapter_files": {
                file: digest(path / file) for file in ("adapter_config.json", "adapter_model.safetensors")
            },
        }
    return result


def check_finished(vlm, args):
    require((args.out / "run-config.json").is_file(), f"缺少运行记录 {args.out}")
    rows, sha = vlm.evaluation_rows(SimpleNamespace(**{**vars(args), "resume_eval": True}))
    metrics = json.loads((args.out / "metrics.json").read_bytes())
    require(metrics["data_sha256"] == sha and metrics["counts"]["all"]["n"] == 60, "基础统计不完整")
    records = vlm.read_rows(args.out / "predictions.jsonl")
    require(
        len(records) == len(rows)
        and all(
            item["id"] == row["id"] and item["gold"] == row["target"] for item, row in zip(records, rows)
        ),
        f"逐题结果不匹配 {args.out}",
    )


def run_groups(vlm, device, backend, base, adapters, inputs, out, jobs, identities, resume):
    for i, (name, order) in enumerate(jobs, 1):
        folder = out / name / order
        args = SimpleNamespace(
            base=base,
            adapter=adapters.get(name),
            data=inputs[order],
            image_root=DATA,
            out=folder,
            device=str(device),
            workers=1,
            max_image_pixels=458752,
            max_new_tokens=320,
            prompt_profile="concise",
            image_position="first",
            limit=None,
            resume_eval=resume,
            post_review=False,
            cited_review=False,
            select_before_answer=False,
            polar_review_form="bare",
            server_url="",
            server_model="",
            server_identity="",
            evaluation_identity={**identities[name], "backend": backend},
        )
        print(f"[{i}/{len(jobs)}] {name}/{order}", flush=True)
        if resume and (folder / "metrics.json").is_file():
            check_finished(vlm, args)
            print("已完成，校验后跳过")
            continue
        if device.type == "cuda":
            import torch

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        vlm.evaluate(args, device)
        check_finished(vlm, args)
    print(f"已核对 {60 * len(jobs)} 条预测，结果保存在 {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *ORDERS], default="all", help="默认执行全部五组")
    parser.add_argument("--work", type=Path, help="训练工作目录，默认自动识别本地或 AutoDL")
    parser.add_argument("--base", type=Path, help="Transformers 底座目录，默认 WORK/base")
    for name in ADAPTERS:
        parser.add_argument(f"--{name}-adapter", type=Path, help=f"指定 {name} 的 LoRA 目录")
    parser.add_argument("--out", type=Path, help="评测输出目录，默认 WORK/results")
    parser.add_argument("--backend", choices=["auto", "torch", "fla"], default="auto")
    parser.add_argument(
        "--prepare-only", action="store_true", help="仅校验页图、生成乱序输入与映射，不使用 GPU"
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印路径和计划，不写入文件")
    parser.add_argument("--resume", action="store_true", help="校验后跳过完成组，续跑中断组")
    args = parser.parse_args()
    work = resolve_work(args.work)
    out = (args.out or work / "results").expanduser().resolve()
    base = (args.base or work / "base").expanduser().resolve()
    models = list(ORDERS) if args.model == "all" else [args.model]
    jobs = [(name, order) for name in models for order in ORDERS[name]]
    adapters = {
        name: (getattr(args, name + "_adapter") or work / ADAPTERS[name]).expanduser().resolve()
        for name in models
        if name in ADAPTERS
    }
    print("工作目录", work, "\n结果目录", out)
    if not args.prepare_only:
        print("基座", base)
        for name, path in adapters.items():
            print(name, path)
        print("评测计划", ", ".join(f"{name}/{order}" for name, order in jobs), len(jobs) * 60, "次问答")
    if args.dry_run:
        return
    require(not out.is_relative_to(DATA.resolve()), "评测结果请保存到固定输入目录以外")
    if not args.prepare_only and not args.resume:
        for name, order in jobs:
            require(not (out / name / order).exists(), f"已有结果 {name}/{order}，请指定 --resume 或新 --out")
    inputs = prepare_inputs(out)
    if args.prepare_only:
        return
    for path in adapters.values():
        require((path / "adapter_model.safetensors").is_file(), f"缺少 LoRA 权重 {path}")
    require((base / "config.json").is_file(), f"缺少基座 {base}，请用 --base 指定模型目录")
    identities = model_identity(base, adapters)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from finetune.core.backend import select_backend
    from finetune.evaluation import inference as vlm

    device = torch.device("cuda:0")
    backend = select_backend(args.backend, device)
    run_groups(vlm, device, backend, base, adapters, inputs, out, jobs, identities, args.resume)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"评测停止，{exc}") from exc
