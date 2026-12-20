"""单独下载训练集分卷或评测集原始文件，仅使用标准库。"""

import argparse
import hashlib
import json
import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "292cc5a00f45501a7a2737d1b168d2881c53faab"
SOURCES = {
    "training": "https://github.com/Yokenhuaigu/Project3-RAG/releases/download/datasets-v1/",
    "evaluation": f"https://raw.githubusercontent.com/Yokenhuaigu/Project3-RAG/{REVISION}/"
    + quote("02-科研PDF问答评测集-60题/"),
}


def matches(path, item):
    if path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]


def receive(root, group, item):
    name = item["name"]
    target = root / "datasets" / group / name
    partial = target.with_name(target.name + ".part")
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink() or partial.is_symlink():
        raise ValueError("数据文件路径异常。")
    if partial.exists() and partial.stat().st_nlink > 1:
        raise ValueError("临时文件存在多个硬链接。")
    if target.exists():
        if matches(target, item):
            print(f"已校验，跳过 {name}", flush=True)
            return
        raise ValueError(f"同名文件与清单不符，请移走或重命名后再试：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        print(f"下载 {name}，已完成 {offset / item['size']:.1%}", flush=True)
        if offset < item["size"]:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with urlopen(Request(SOURCES[group] + quote(name), headers=headers), timeout=60) as response:
                    if response.status == 200:
                        offset = 0
                    elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise ValueError("下载服务器返回的续传位置异常。")
                    with partial.open("ab" if offset else "wb") as stream:
                        last_update = time.monotonic()
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                            if time.monotonic() - last_update >= 5:
                                print(f"{name}  {stream.tell() / item['size']:.1%}", flush=True)
                                last_update = time.monotonic()
            except (OSError, HTTPException) as error:
                if isinstance(error, HTTPError) and error.code == 404:
                    raise ValueError(f"找不到数据文件（HTTP 404）：{SOURCES[group]}{quote(name)}") from None
                if attempt == 2:
                    raise
                print(f"下载中断，正在重试（{type(error).__name__}）。", flush=True)
                time.sleep(2 ** attempt)
                continue
        if matches(partial, item):
            partial.rename(target)
            return
        if partial.stat().st_size >= item["size"]:
            partial.unlink()
    raise ValueError(f"文件未通过校验，请重新执行下载命令：{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=SOURCES)
    manifest = json.loads(Path(__file__).with_name("dataset-files.json").read_text(encoding="utf-8"))
    for group in parser.parse_args().groups:
        for item in manifest[group]:
            receive(ROOT, group, item)
        print(f"下载和校验完成：{ROOT / 'datasets' / group}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError) as exc:
        sys.exit(f"数据集下载失败：{exc}")
