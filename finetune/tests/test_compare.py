"""Regression tests for the two published LoRA evaluation tables."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from finetune import compare
from finetune.evaluation import metrics


def answer(*ids):
    claim = {"text": "正确答案", "references": [{"source_id": k} for k in ids]}
    return {"output": json.dumps({"status": "answerable", "claims": [claim]})}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "q",
            "images": {"P1": "pages/A-p2.png", "P2": "pages/A-p5.png", "P3": "pages/B-p5.png"},
        }
        self.gold = {
            "answerable": True,
            "reference_answer": "正确答案",
            "required_points": ["正确答案"],
            "evidence_groups": [
                [{"paper_id": "A", "page": 1}, {"paper_id": "A", "page": 2}],
                [{"paper_id": "A", "page": 5}],
            ],
        }

    def score(self, pred):
        return metrics.score_row("standard", "shuffled", self.row, self.gold, dict(pred, question="测试"))

    def test_citation_groups_and_identity(self):
        self.assertEqual(self.score(answer("P1", "P2"))["自动覆盖"], 1)
        self.assertEqual(self.score(answer("P1"))["自动覆盖"], 0)
        self.assertEqual(self.score(answer("P1", "P3"))["自动覆盖"], 0)
        self.row["images"]["P2"], self.row["images"]["P3"] = (
            self.row["images"]["P3"],
            self.row["images"]["P2"],
        )
        self.assertEqual(self.score(answer("P1", "P3"))["自动覆盖"], 1)

    def test_review(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            pred = answer("P1", "P2")
            pred["output"] = json.dumps(json.loads(pred["output"]), ensure_ascii=False).replace(
                "正确答案", "同义改写"
            )
            row = self.score(pred)
            self.assertEqual(metrics.apply_review([row.copy()], path), 1)
            row.update(判定="1", 引用修正="0")
            metrics.csv_write(path, [row])
            with self.assertRaises(ValueError):
                metrics.apply_review([row.copy()], path)
            row["修正理由"] = "第5页没有支持第二个要点"
            metrics.csv_write(path, [row])
            self.assertEqual(metrics.apply_review([row], path), 0)
            self.assertEqual(row["答对且引全出处"], 0)

    def test_refusal(self):
        self.gold.update(answerable=False, evidence_groups=[])
        self.assertEqual(self.score({"output": '{"status":"insufficient","claims":[]}'})["判定"], "1")
        self.assertEqual(self.score({"output": ""})["判定"], "0")
        self.assertEqual(self.score({"output": "无依据"})["JSON 可解析"], 0)

    def test_intersection_and_denominators(self):
        rows = []
        for model, order in compare.JOBS:
            original = order == "original"
            for i in range(60):
                rows.append(
                    {
                        "模型": metrics.NAMES[model],
                        "顺序": metrics.ORDER_NAMES[order],
                        "题号": str(i),
                        "JSON 可解析": int(i != 59),
                        "评分项": "答案完整正确" if i < 50 else "正确拒答",
                        "判定": str(int(i < (25 if original else 35) or 50 <= i < 54)),
                        "答对且引全出处": int(i in (range(10) if original else range(7, 17))),
                    }
                )
        first, second = metrics.summarize(rows).values()
        self.assertEqual(
            first["base"], {"JSON 可解析": 59, "答案完整正确": 25, "答对且引全出处": 10, "正确拒答": 4}
        )
        self.assertEqual(
            second["standard"],
            {
                "原序完整答对": 25,
                "乱序完整答对": 35,
                "双序平均答对率": 0.6,
                "两次都答对且引全出处": 3,
                "原序正确拒答": 4,
                "乱序正确拒答": 4,
            },
        )


if __name__ == "__main__":
    unittest.main()
