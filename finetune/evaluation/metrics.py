"""逐题自动评分、人工复核与两张实验结果表。"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from finetune.core.prompt import tokenize
from finetune.core.schemas import VisualAnswerOutput
from finetune.evaluation import JOBS
from finetune.prepare_data import require

NUMBER = re.compile(r"(?<!\w)[+\-−]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?%?")
STOPWORDS = {"a", "an", "the", "of", "in", "on", "is", "are", "was", "were", "and"}
KEYS = ("模型", "顺序", "题号", "记录摘要")
EDIT = ("判定", "引用修正", "修正理由")
NAMES = {"base": "Qwen3.5-2B 底座", "standard": "普通微调", "consistency": "一致性微调"}
ORDER_NAMES = {"original": "原序", "shuffled": "乱序"}


def answer_tokens(value):
    return [word for word in tokenize(value) if word not in STOPWORDS]


def token_f1(pred, gold):
    left, right = Counter(answer_tokens(pred)), Counter(answer_tokens(gold))
    total = sum(left.values()) + sum(right.values())
    return float(2 * sum((left & right).values()) / total) if total else 0.0


def answer_numbers(text):
    return Counter(n.replace(",", "").replace("−", "-").lstrip("+") for n in NUMBER.findall(text))


def matches(pred, gold):
    if not pred or not gold:
        return False
    if answer_numbers(pred) != answer_numbers(gold):
        return False
    p, g = answer_tokens(pred), answer_tokens(gold)
    if g in (["yes"], ["no"], ["是"], ["否"]):
        return bool(p) and p[0] == g[0]
    return token_f1(pred, gold) >= 0.70


def grade_answer(claims, expected):
    answer = " ".join(claim["text"] for claim in claims)
    gold = " ".join(claim["text"] for claim in expected)
    predicted_ids = {sid for claim in claims for sid in claim["source_ids"]}
    gold_ids = {ref["source_id"] for claim in expected for ref in claim["references"]}
    return answer, predicted_ids, matches(answer, gold), bool(predicted_ids) and predicted_ids == gold_ids


def score_row(model, order, row, gold, pred):
    # The shuffled row has already been verified against the original and its permutation.
    pages = {sid: Path(path).stem for sid, path in row["images"].items()}
    groups = [{f"{s['paper_id']}-p{s['page']}" for s in group} for group in gold["evidence_groups"]]
    text = pred["output"]
    try:
        parsed = VisualAnswerOutput.model_validate_json(text)
    except ValidationError:
        parsed = None
    claims = parsed.claims if parsed else []
    refs = {ref.source_id for c in claims for ref in c.references}
    cited = {pages[sid] for sid in refs if sid in pages}
    covered = bool(groups) and refs <= pages.keys() and all(group & cited for group in groups)
    refused = parsed and parsed.status == "insufficient" and not claims
    answer = " ".join(c.text for c in claims)
    # Only determine unequivocal cases. A paraphrase is never rejected by token overlap.
    answerable = gold["answerable"]
    if not text.strip():
        decision = "0"
    elif refused:
        decision = str(int(not answerable))
    elif answerable and parsed and parsed.status == "answerable" and answer == gold["reference_answer"]:
        decision = "1"
    else:
        decision = ""
    signature = json.dumps([model, order, row["id"], text, gold, pages], ensure_ascii=False, sort_keys=True)
    return {
        "模型": NAMES[model],
        "顺序": ORDER_NAMES[order],
        "题号": row["id"],
        "记录摘要": hashlib.sha256(signature.encode()).hexdigest(),
        "评分项": "答案完整正确" if answerable else "正确拒答",
        "问题": pred["question"],
        "参考答案": gold["reference_answer"],
        "必答要点": " ｜ ".join(gold["required_points"]),
        "模型回答": answer or text,
        "模型输出": text,
        "JSON 可解析": int(parsed is not None),
        "引用页": " ｜ ".join(f"{sid}={pages.get(sid, '无效')}" for sid in sorted(refs)),
        "必要证据组": " ｜ ".join(" / ".join(sorted(group)) for group in groups),
        "候选页": " ｜ ".join(f"{sid}={p}" for sid, p in pages.items()),
        "自动覆盖": int(covered) if answerable else "",
        "判定": decision,
        "引用修正": "",
        "修正理由": "",
    }


def csv_write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # Treat model-generated strings as text when opened in a spreadsheet.
            writer.writerow(
                {
                    k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
                    for k, v in row.items()
                }
            )
    tmp.replace(path)


def apply_review(rows, path):
    if not path.is_file():
        csv_write(path, rows)

    def key(row):
        return tuple(row[k] for k in KEYS)

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames == list(rows[0]), "请保留 review.csv 原始列名和顺序，并使用 UTF-8 CSV")
        saved = list(reader)
    index = {key(r): r for r in saved}
    require(
        len(saved) == len(index) == len(rows) and set(index) == {key(r) for r in rows},
        "复核表有缺失、重复或预测已变化，请核对题号和记录摘要",
    )
    pending = 0
    for row in rows:
        source = index[key(row)]
        for field in EDIT:
            require(isinstance(source[field], str), f"复核表缺少字段 {field}")
            row[field] = source[field].strip()
        label, override, reason = (row[k] for k in EDIT)
        require(label in ("", "0", "1") and override in ("", "0", "1"), f"请填 0 或 1 {key(row)[:3]}")
        require(
            not override or (reason and row["自动覆盖"] != ""),
            f"仅可答题允许修正引用，须填写理由 {key(row)[:3]}",
        )
        pending += not label
        row["引用完整"] = override or row["自动覆盖"]
        row["答对且引全出处"] = (
            int(label == "1" and int(row["引用完整"]) == 1) if label and row["引用完整"] != "" else ""
        )
    return pending


def summarize(rows):
    stats = {}
    for model, order in JOBS:
        group = [r for r in rows if r["模型"] == NAMES[model] and r["顺序"] == ORDER_NAMES[order]]

        def hits(field):
            return {r["题号"] for r in group if r["评分项"] == field and r["判定"] == "1"}

        stats[model, order] = (
            sum(r["JSON 可解析"] for r in group),
            len(hits("答案完整正确")),
            {r["题号"] for r in group if r["答对且引全出处"] == 1},
            len(hits("正确拒答")),
        )
    first = {}
    for model in ("base", "standard"):
        valid, correct, cited, refused = stats[model, "original"]
        first[model] = {
            "JSON 可解析": valid,
            "答案完整正确": correct,
            "答对且引全出处": len(cited),
            "正确拒答": refused,
        }
    second = {}
    for model in ("standard", "consistency"):
        _, a, ac, ar = stats[model, "original"]
        _, b, bc, br = stats[model, "shuffled"]
        second[model] = {
            "原序完整答对": a,
            "乱序完整答对": b,
            "双序平均答对率": (a + b) / 100,
            "两次都答对且引全出处": len(ac & bc),
            "原序正确拒答": ar,
            "乱序正确拒答": br,
        }
    return {"底座与普通微调": first, "普通微调与一致性微调": second}


def render(summary):
    def cell(name, n):
        if name == "双序平均答对率":
            return f"{n:.0%}"
        if name == "JSON 可解析":
            return f"{n}/60"
        if name in ("原序正确拒答", "乱序正确拒答"):
            return f"{n}/10"
        total = 10 if name == "正确拒答" else 50
        return f"{n}/{total}（{n / total:.0%}）"

    lines = ["# 生成模型微调测评"]
    for title, table in summary.items():
        a, b = table
        lines.extend(["", f"## {title}", "", f"| 指标 | {NAMES[a]} | {NAMES[b]} |", "|---|---:|---:|"])
        for name in table[a]:
            lines.append(f"| {name} | {cell(name, table[a][name])} | {cell(name, table[b][name])} |")
    return "\n".join(lines) + "\n"
