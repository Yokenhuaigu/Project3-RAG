"""下载第 250 步的两组原始 LoRA 对照权重并校验 SHA-256。"""

import argparse
import json
import sys
from http.client import HTTPException
from pathlib import Path

if __package__:
    from .download_datasets import ROOT, SOURCES, receive
else:
    from download_datasets import ROOT, SOURCES, receive


def main():
    folder = ROOT / "finetune/reference"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", action="store_true", help="仅下载训练统计和评测配置，不下载权重")
    args = parser.parse_args()
    files = json.loads(Path(__file__).with_name("reference-files.json").read_bytes())
    SOURCES["reference"] = (
        "https://raw.githubusercontent.com/Yokenhuaigu/Project3-RAG/"
        "lora-v1/finetune/reference/"
    )
    for path, info in files.items():
        method = path.split("/")[0]
        is_record = method == "results" or path.endswith("/steps.jsonl")
        if is_record != args.records:
            continue
        item = {"name": path, **info}
        if path.endswith(".safetensors"):
            item.update(name=f"{method}-step-0250.safetensors", release="lora-v1")
        receive(ROOT, "reference", item, target=folder / path)
    print(f"对照资料已下载并校验：{folder}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError, KeyError) as exc:
        sys.exit(f"下载对照资料失败：{exc}")
