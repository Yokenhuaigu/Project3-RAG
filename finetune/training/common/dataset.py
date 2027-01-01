"""按真实提示词模板和图片网格计数，训练时再与正式编码逐行核对。"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from finetune.core import model

from .batching import collate

HERE = Path("training_standard")


def encoder():
    return model.Encoder(Path(os.environ["BASE"]), 458752, prompt_profile="concise", image_position="first")


def data(name):
    meta = json.loads((HERE / f"{name}.json").read_bytes())
    path = Path(f"{name}.jsonl")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("数据指纹已变化")
    rows = model.read_rows(path)
    if len(rows) != meta["rows"]:
        raise ValueError("样本数错误")
    return meta, rows


class CountTokens:
    def __init__(self, processor):
        self.proc = processor
        self.apply_chat_template = processor.apply_chat_template

    @lru_cache(maxsize=65536)
    def extra(self, path):
        proc = self.proc.image_processor
        with Image.open(path) as im:
            return proc.get_number_of_image_patches(im.height, im.width) // proc.merge_size**2 - 1

    def __call__(self, *, text, images, return_tensors):
        n = len(self.proc.tokenizer(text[0])["input_ids"])
        return n + sum(self.extra(p) for p in images or [])


def measure(name):
    meta, rows = data(name)
    enc = encoder()
    enc.processor = CountTokens(enc.processor)
    sizes = {}
    with patch.object(model, "image_inputs", lambda r, d: (list(r["images"].values()), [])):
        for i, r in enumerate(rows):
            length, _ = enc.inputs(r, Path.cwd())
            y = enc.target(r).numel()
            sizes[r["id"]] = [length + y, y, len(r["images"])]
            if i % 1000 == 0:
                print(i, sizes[r["id"]], flush=True)
    for key in range(3):
        v = sorted(s[key] for s in sizes.values())
        print(key, [v[int((len(v) - 1) * q)] for q in (0, 0.5, 0.9, 0.99, 1)])
    model.dump(HERE / f"{name}-sizes.json", dict(sha256=meta["sha256"], sizes=sizes))


class Dataset:
    def __init__(self, name):
        self.meta, rows = data(name)
        self.rows = {r["id"]: r for r in rows}
        info = json.loads((HERE / f"{name}-sizes.json").read_bytes())
        self.sizes = info["sizes"]
        if info["sha256"] != self.meta["sha256"] or self.rows.keys() != self.sizes.keys():
            raise ValueError("长度表与数据不一致")
        self.enc = encoder()

    def encode(self, k):
        row = self.rows[k]
        x, _ = self.enc.inputs(row, Path.cwd())
        y = self.enc.target(row)
        actual = [x["input_ids"].numel() + y.numel(), y.numel(), len(row["images"])]
        if actual != self.sizes[k]:
            raise ValueError((k, actual, self.sizes[k]))
        return x, y

    def batch(self, ids):
        return collate([self.encode(k) for k in ids], self.enc.tokenizer.pad_token_id)
