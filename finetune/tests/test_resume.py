"""Small real AdamW/dropout runs for both training loops, no model download."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from finetune.core.checkpoint import RunState
from finetune.training.consistency import train as consistency
from finetune.training.standard import train as standard


class MiniAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(8, 8, bias=False).requires_grad_(False)
        self.lora_A = torch.nn.Linear(8, 2, bias=False)
        self.lora_B = torch.nn.Linear(2, 8, bias=False)
        self.drop = torch.nn.Dropout(0.05)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x)))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ds = SimpleNamespace(
            sizes={str(i): [30, 5, 0] for i in range(7864)},
            rows={str(i): {"origin": "real_top8" if i < 2620 else "other"} for i in range(7864)},
            batch=lambda ids: ids,
            meta={"preview": False, "sha256": "test"},
        )

    def run_arm(self, arm, root, *, interrupt=False, resume=False, single=False, stop=50):
        folder = root / arm.OUT.name
        root.mkdir(exist_ok=True)
        torch.manual_seed(20261208)
        random.seed(1)
        np.random.seed(2)
        model = MiniAdapter().to(self.device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=8e-5, fused=self.device.type == "cuda")
        calls = 0

        def update(ds, keys, limits, m, optimizer, *unused):
            nonlocal calls
            calls += 1
            if interrupt and calls == 24:
                raise InterruptedError
            if calls == 4 and not resume:
                limits["text"] = 2
            if resume:
                self.assertEqual(limits["text"], 2)
            x = (
                torch.randn(len(keys), 8, device=self.device)
                + random.random()
                + np.random.random()
                + int(keys[0]) / 8000
            )
            loss = m(x).square().mean()
            loss.backward()
            return (loss.item() if arm is standard else [loss.item(), loss.item(), 0, 0]), [len(keys)]

        def export(m, path):
            path.mkdir()
            (path / "adapter_config.json").write_text("{}")
            torch.save(m.state_dict(), path / "adapter_model.safetensors")

        with (
            patch.dict(os.environ, BASE="test"),
            patch.multiple(
                arm, OUT=folder, HERE=root, accumulate=update, log=lambda **kw: None, memory=lambda: {}
            ),
            patch.object(arm, "save_adapter", export),
            patch.object(torch.cuda, "get_device_name", return_value="test"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "synchronize"),
        ):
            arm.train(
                self.ds, model, params, opt, limits={"text": 1 if single else 8}, resume=resume, stop_at=stop
            )
        return calls

    def test_both_arms(self):
        print("Test device", self.device)
        a, b = self.root / "normal", self.root / "interrupted"
        for arm in (standard, consistency):
            self.run_arm(arm, a)
            with self.assertRaises(InterruptedError):
                self.run_arm(arm, b, interrupt=True)
            folder = b / arm.OUT.name
            log = folder / "steps.jsonl"
            with log.open("ab") as stream:
                stream.write(b'{"step":')
            if arm is standard:
                original = log.read_bytes()
                with self.assertRaises(ValueError):
                    self.run_arm(arm, b, resume=True, single=True)
                self.assertEqual(log.read_bytes(), original)
            self.assertEqual(self.run_arm(arm, b, resume=True), 30)

            def records(path):
                data = list(map(json.loads, path.read_bytes().splitlines()))
                for r in data:
                    r.pop("seconds")
                return data

            self.assertEqual(records(log), records(a / arm.OUT.name / "steps.jsonl"))
            self.assertEqual(self.run_arm(arm, b, resume=True), 0)
            self.assertEqual(self.run_arm(arm, a, resume=True, stop=None), 442)
            self.assertEqual(self.run_arm(arm, b, resume=True, stop=250), 200)
            self.assertEqual(self.run_arm(arm, b, resume=True, stop=None), 242)
            self.assertEqual(self.run_arm(arm, b, resume=True, stop=None), 0)
            self.assertEqual(records(log), records(a / arm.OUT.name / "steps.jsonl"))
            self.assertEqual(len(records(log)), 492)
            self.assertEqual(records(log)[-1]["seen"], 7864)
            if arm is consistency:
                self.assertEqual(records(log)[-1]["paired_seen"], 2620)
            for step in ("step-0050", "step-0100", "step-0250", "epoch-1"):

                def weights(d):
                    return torch.load(
                        d / arm.OUT.name / step / "adapter_model.safetensors",
                        weights_only=True,
                        map_location="cpu",
                    )

                got, expected = weights(b), weights(a)
                self.assertTrue(all(torch.equal(got[k], v) for k, v in expected.items()))

    def test_atomic_failure(self):
        m = MiniAdapter()
        opt = torch.optim.AdamW(m.parameters())
        state = RunState(self.root / "standard", m, opt, {}, [[i] for i in range(11)], {}, identity={}, resume=False)
        checkpoint = state.folder / "resume.pt"
        original = checkpoint.read_bytes()
        with patch.object(torch, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            state.commit(10, 10)
        self.assertEqual(checkpoint.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
