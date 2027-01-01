"""单独下载训练集分卷或评测集原始文件，仅使用标准库。"""

import argparse
import hashlib
import json
import sys
import tempfile
import time
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "datasets-v2"
RETRIEVAL = "evaluation-retrieval.zip"
LEGACY_GUIDES = (
    {
        "size": 3224,
        "sha256": "c6dc2f59a6c1253048da1e86af7119c0d841edf93b26a244b444483942dc58ed",
    },
    {
        "size": 3231,
        "sha256": "f4089a17be4cd848bac1ee50d6d2d27efd0a803673d092faadffbab4c17b40ab",
    },
)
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


def receive(root, group, item, *, target=None):
    name = item["name"]
    if "release" in item:
        source = "https://github.com/Yokenhuaigu/Project3-RAG/releases/download/" + quote(item["release"]) + "/"
    else:
        source = SOURCES[group]
    url = source + quote(name)
    if target is None:
        target = root / "datasets" / group / name
    partial = target.with_name(target.name + ".part")
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink() or partial.is_symlink():
        raise ValueError("数据文件路径异常。")
    if partial.exists() and partial.stat().st_nlink > 1:
        raise ValueError("临时文件存在多个硬链接。")
    update_guide = group == "evaluation" and name == "使用说明.md"
    if target.exists():
        if matches(target, item):
            print(f"已校验，跳过 {name}", flush=True)
            return
        if not update_guide or not any(matches(target, old) for old in LEGACY_GUIDES):
            raise ValueError(f"同名文件与清单不符，请移走或重命名后再试：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        print(f"下载 {name}，已完成 {offset / item['size']:.1%}", flush=True)
        if offset < item["size"]:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with urlopen(Request(url, headers=headers), timeout=60) as response:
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
                    raise ValueError(f"找不到数据文件（HTTP 404）：{url}") from None
                if attempt == 2:
                    raise
                print(f"下载中断，正在重试（{type(error).__name__}）。", flush=True)
                time.sleep(2 ** attempt)
                continue
        if matches(partial, item):
            if update_guide and target.exists():
                if target.is_symlink() or not any(matches(target, old) for old in LEGACY_GUIDES):
                    raise ValueError("评测集说明已更改，请先保存本地修改。")
                partial.replace(target)
            else:
                partial.rename(target)
            return
        if partial.stat().st_size >= item["size"]:
            partial.unlink()
    raise ValueError(f"文件未通过校验，请重新执行下载命令：{name}")


def install_retrieval(folder):
    """Install the verified archive without overwriting modified evidence."""
    dest = folder / "retrieval"
    with zipfile.ZipFile(folder / RETRIEVAL) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != 138:
            raise ValueError("检索包应包含 136 张页图、样本文件和清单")
        missing = []
        for name in names:
            path = dest / name
            if name not in {"samples.jsonl", "manifest.json"} and not (
                name == "pages/" + path.name and path.suffix == ".png" and ":" not in name
            ):
                raise ValueError(f"检索包路径异常：{name}")
            if dest.is_symlink() or path.is_symlink() or path.resolve() != folder.resolve() / "retrieval" / name:
                raise ValueError(f"检索文件路径异常：{path}")
            if path.exists():
                if not path.is_file() or path.read_bytes() != archive.read(name):
                    raise ValueError(f"检索文件与原始数据不符，请先备份并移走：{path}")
            else:
                missing.append(name)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            for name in missing:
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                staged = Path(tmp) / "page"
                staged.write_bytes(archive.read(name))
                if path.exists():
                    raise ValueError(f"检索文件已存在：{path}")
                staged.rename(path)
    print(f"检索数据已校验，补齐 {len(missing)} 个文件")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=SOURCES)
    manifest = json.loads(Path(__file__).with_name("dataset-files.json").read_text(encoding="utf-8"))
    for group in parser.parse_args().groups:
        for item in manifest[group]:
            receive(ROOT, group, item)
            if group == "evaluation" and item["name"] == RETRIEVAL:
                install_retrieval(ROOT / "datasets" / group)
        print(f"下载和校验完成：{ROOT / 'datasets' / group}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError) as exc:
        sys.exit(f"数据集下载失败：{exc}")
