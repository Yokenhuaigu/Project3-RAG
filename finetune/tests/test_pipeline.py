"""核对训练双视图的图文、引用和评测数据隔离。"""

import unittest

import torch

from finetune.evaluation.shuffle import IDS
from finetune.training.consistency.loss import Alignment, distributions, divergence, pair


class TestTrainingPair(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "sample-1",
            "images": {p: f"{p}.png" for p in IDS},
            "payload": {"sources": [{"source_id": p, "text": p} for p in IDS]},
            "target": {"claims": [{"references": [{"source_id": "P3"}]}]},
        }

    def test_pair_alignment(self):
        left, right, mapping = pair(self.row)
        self.assertEqual((left, right, mapping), pair(self.row))
        self.assertEqual(set(mapping.values()), set(IDS))
        for old, new in mapping.items():
            self.assertNotEqual(old, new)
            self.assertEqual(left["images"][old], right["images"][new])
            source = right["payload"]["sources"][IDS.index(new)]
            self.assertEqual(source["text"] + ".png", right["images"][new])
        for view in (left, right):
            ref = view["target"]["claims"][0]["references"][0]["source_id"]
            self.assertEqual(view["images"][ref], "P3.png")

    def test_reject_evaluation_row(self):
        with self.assertRaisesRegex(ValueError, "禁止将评估数据用于训练"):
            pair(dict(self.row, gold_source_groups=[]))

    def test_consistency_loss_aligns_reordered_references(self):
        digits = list(range(8))
        spec = Alignment([0], [1], digits, digits[::-1])
        logits = torch.arange(16.0).reshape(1, 2, 8)
        shuffled = logits.clone()
        shuffled[0, 1] = logits[0, 1].flip(0)
        teacher = distributions(logits, spec, student=False)
        student = distributions(shuffled, spec, student=True)
        torch.testing.assert_close(divergence(teacher, student), torch.zeros(2))
        unaligned = distributions(shuffled, spec, student=False)
        self.assertGreater(divergence(teacher, unaligned)[1].item(), 0)
