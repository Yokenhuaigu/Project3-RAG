"""按《项目测评说明》第 4 节汇总五组预测。无需 GPU 或模型权重。"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.evaluate import DATA, SHUFFLE_SHA, resolve_work
from finetune.evaluation import JOBS, shuffle
from finetune.evaluation.metrics import (
    apply_review,
    csv_write,
    render,
    score_row,
    summarize,
)
from finetune.prepare_data import ROOT, digest, require

JUDGMENTS_SHA = "a59949d951b7fc9383893a854e24be34ad7df17f44609f62365e9e5ef8b7e30e"


def read_json(path):
    return json.loads(path.read_bytes())


def indexed(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {r["id"]: r for r in rows}
    require(len(result) == len(rows) == 60, f"需要 60 个不重复题号，检查 {path}")
    return result


def load_inputs(results):
    original = DATA / "samples.jsonl"
    require(original.is_file(), "缺少检索数据，请运行 python scripts/download_datasets.py evaluation")
    require(digest(original) == shuffle.DIGEST, "原序输入校验失败")
    rows = indexed(original)
    mapping = read_json(results / "inputs/mapping.json")
    require(
        mapping["seed"] == shuffle.SEED
        and mapping["original"] == shuffle.DIGEST
        and mapping["old_to_new"] == shuffle.permutations(rows.values()),
        "乱序映射不匹配",
    )
    shuffled = results / "inputs/shuffle.jsonl"
    require(digest(shuffled) == mapping["files"]["shuffle"] == SHUFFLE_SHA, "乱序输入校验失败")
    other = indexed(shuffled)
    for key, row in rows.items():
        require(shuffle.reorder(row, mapping["old_to_new"][key]) == other[key], f"乱序引用不一致 {key}")

    candidates = [ROOT / "datasets/evaluation/judgments.jsonl", *ROOT.glob("02-*/judgments.jsonl")]
    path = next(
        (
            p
            for p in candidates
            if p.is_file()
            and hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == JUDGMENTS_SHA
        ),
        None,
    )
    require(
        path, "请准备仓库原始评分标注 judgments.jsonl，可运行 python scripts/download_datasets.py evaluation"
    )
    gold = indexed(path)
    require(
        gold.keys() == rows.keys()
        and Counter(j["answerable"] for j in gold.values()) == {True: 50, False: 10},
        "评测题号或分母不一致",
    )
    for key, row in rows.items():
        j = gold[key]
        require(
            j["paper_id"] == row["paper_id"]
            and j["required_points"] == row["required_points"]
            and j["answerable"] == (row["target"]["status"] == "answerable"),
            f"标注不匹配 {key}",
        )
    return {"original": rows, "shuffled": other}, gold


def load_predictions(results, inputs):
    identities = {}
    common = None
    predictions = {}
    for model, order in JOBS:
        folder = results / model / order
        config = read_json(folder / "run-config.json")
        expected = shuffle.DIGEST if order == "original" else SHUFFLE_SHA
        require(
            config["data_sha256"] == expected
            and config["rows"] == 60
            and config["prompt_profile"] == "concise"
            and config["image_position"] == "first"
            and config["max_image_pixels"] == 458752
            and config["max_new_tokens"] == 320
            and not config["post_review"]
            and bool(config["adapter"]) == (model != "base"),
            f"评测设置不一致 {folder}",
        )
        identity = config.get("evaluation_identity", {})
        signature = (identity.get("weights", config["base"]), identity.get("backend"))
        if common is None:
            common = signature
        require(common == signature, f"底座或计算后端不一致 {folder}")
        adapter = identity.get("adapter_files", config["adapter"])
        require(identities.setdefault(model, adapter) == adapter, f"同一模型的两次权重不一致 {folder}")
        preds = indexed(folder / "predictions.jsonl")
        require(preds.keys() == inputs[order].keys(), f"题号不匹配 {folder}")
        for key, pred in preds.items():
            row = inputs[order][key]
            require(
                pred["question"] == row["payload"]["question"]
                and pred["gold"] == row["target"]
                and isinstance(pred["output"], str),
                f"问题或参考答案不匹配 {folder} {key}",
            )
        predictions[model, order] = preds
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--results", type=Path, help="包含五组预测和 inputs 的目录")
    paths.add_argument("--work", type=Path, help="评测时的工作目录")
    args = parser.parse_args()
    results = args.results.expanduser().resolve() if args.results else resolve_work(args.work) / "results"
    inputs, gold = load_inputs(results)
    preds = load_predictions(results, inputs)
    rows = [
        score_row(m, o, row, gold[key], preds[m, o][key]) for m, o in JOBS for key, row in inputs[o].items()
    ]
    review = results / "review.csv"
    pending = apply_review(rows, review)
    if pending:
        print(f"请在 {review} 中补齐 {pending} 行空白判定，填 1 或 0，保存后重新执行同一命令。")
        return
    summary = summarize(rows)
    report = render(summary)
    csv_write(results / "detailed_scores.csv", rows)
    (results / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (results / "comparison.md").write_text(report, encoding="utf-8")
    print(report)
    print("结果目录", results)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        sys.exit(f"评分停止，请检查评测结果和标注文件。{exc}")
