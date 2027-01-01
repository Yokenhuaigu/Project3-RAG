"""Build the shared training dataset from the released ZIPs, without loading GPU weights."""

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_WORK = ROOT / "output" / "finetune"
DIGEST = "97f55dcf95acfce510e99b3043913632a39f0c87524f0a6220c8647293644b73"
SOURCES = [
    ("controlled/samples.jsonl", "controlled", 4900),
    ("real.jsonl", "real_top8", 2620),
    ("real-swaps.jsonl", "controlled_page_swap", 344),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configure(base, work):
    os.environ.update(BASE=str(base), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.chdir(work)


def build(folder, work, check_only=False):
    manifest = json.loads((ROOT / "scripts/dataset-files.json").read_bytes())
    paper_file = next(
        (
            p
            for p in (ROOT / "datasets/evaluation/papers.json", *ROOT.glob("02-*/papers.json"))
            if p.is_file()
        ),
        None,
    )
    expected = next(x["sha256"] for x in manifest["evaluation"] if x["name"] == "papers.json")
    require(paper_file and digest(paper_file) == expected, "请准备原始评测集 papers.json")
    held = {re.sub(r"v\d+$", "", p["paper_id"]) for p in json.loads(paper_file.read_bytes())}
    require(len(held) == 10, "评测论文数量异常")
    with ExitStack() as stack:
        files = {}
        for item in manifest["training"]:
            if not item["name"].endswith(".zip"):
                continue
            path = folder / item["name"]
            require(path.is_file() and digest(path) == item["sha256"], f"训练分卷缺失或校验失败 {path}")
            z = stack.enter_context(zipfile.ZipFile(path))
            for name in z.namelist():
                if "/" in name and not name.endswith("/"):
                    files[name.split("/", 1)[1]] = (z, name)

        def read(key):
            archive, name = files[key]
            return archive.read(name)

        def check_paper(pid):
            require(re.sub(r"v\d+$", "", pid) not in held, f"训练集与评测论文重叠 {pid}")

        for line in read("controlled/audit.jsonl").splitlines():
            for evidence in json.loads(line)["evidence"]:
                check_paper(evidence["paper_id"])
        combined = hashlib.sha256()
        ids, images, sources = set(), {}, []
        if not check_only:
            (work / "training_standard").mkdir(parents=True, exist_ok=True)
            (work / "training_consistency").mkdir(exist_ok=True)
            tmp = work / "samples.jsonl.tmp"
            out = stack.enter_context(tmp.open("wb"))
        for name, origin, count in SOURCES:
            raw = read(name)
            sources.append([name, origin, hashlib.sha256(raw).hexdigest(), count])
            lines = raw.splitlines()
            require(len(lines) == count, name)
            for line in lines:
                row = json.loads(line)
                key = row["id"]
                require(key not in ids and row["origin"] == origin, key)
                ids.add(key)
                check_paper(row["paper_id"])
                evidence = {s["source_id"]: s for s in row["payload"]["sources"]}
                require(len(evidence) == 8, key)
                for claim in row["target"]["claims"]:
                    require(all(r["source_id"] in evidence for r in claim["references"]), key)
                for sid, value in row["images"].items():
                    require(re.fullmatch(r"pages/[0-9a-f]{64}\.png", value), value)
                    rel = (Path(name).parent / value).as_posix()
                    row["images"][sid] = rel
                    sha = evidence[sid]["image_sha256"]
                    if rel not in images:
                        data = read(rel)
                        require(hashlib.sha256(data).hexdigest() == sha, rel)
                        images[rel] = sha
                        if not check_only:
                            dest = work / rel
                            require(dest.resolve().is_relative_to(work), rel)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            if not dest.exists() or digest(dest) != sha:
                                dest.write_bytes(data)
                    require(images[rel] == sha, key)
                payload = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                combined.update(payload)
                if not check_only:
                    out.write(payload)
            print(name, count, flush=True)
        require(combined.hexdigest() == DIGEST and len(images) == 10373, "合并数据或图片数与原实验不一致")
    print(f"校验通过 {len(ids)} 条样本，{len(images)} 张页图，SHA256={DIGEST}")
    if not check_only:
        tmp.replace(work / "samples.jsonl")
        meta = dict(
            preview=False,
            rows=len(ids),
            counts={o: n for _, o, n in SOURCES},
            images=len(images),
            sha256=DIGEST,
            sources=sources,
            hold_papers_sha256=expected,
            hold_overlap=0,
        )
        (work / "training_standard/samples.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def prepare(base, work, folder):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    configure(base, work)
    from finetune.training.common import dataset
    from finetune.training.common.batching import buckets, epoch
    from finetune.training.consistency import audit as checks

    if not (work / "samples.jsonl").exists() or not (work / "training_standard/samples.json").exists():
        build(folder, work)
    if not Path("training_standard/samples-sizes.json").exists():
        dataset.measure("samples")
    ds = dataset.Dataset("samples")
    require(ds.meta["sha256"] == DIGEST and ds.meta["hold_overlap"] == 0, "数据校验失败")
    plan = epoch(ds.sizes)
    pairs = sum(ds.rows[k]["origin"] == "real_top8" for batch in plan[:250] for k in batch)
    require(len(plan) == 492 and pairs == 1330, "训练顺序异常")
    audit = checks.check(ds)
    audit["shuffled_sizes"] = checks.measure_pairs(ds)
    for filename, value in [("training_consistency/audit.json", audit), ("order.json", plan)]:
        tmp = Path(filename + ".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(filename)
    print("准备完成", {k: len(v) for k, v in buckets(ds.sizes).items()}, "配对", len(audit["shuffled_sizes"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/training")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--check-only", action="store_true", help="仅在内存中验证 ZIP、页图、引用和数据摘要")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.check_only:
        build(args.data.resolve(), work, True)
    else:
        base = (args.base or work / "base").resolve()
        require((base / "config.json").is_file(), f"缺少基座模型 {base}")
        work.mkdir(parents=True, exist_ok=True)
        prepare(base, work, args.data.resolve())
