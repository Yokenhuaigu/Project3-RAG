"""从 GitHub Release 安装原实验版本的 Qwen3.5-2B Transformers 底座。"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

if __package__:
    from .download_datasets import ROOT, matches, receive
else:
    from download_datasets import ROOT, matches, receive


def install(work, manifest):
    dest = work / "base"
    cache = work / ".model-release" / manifest["release"]
    for folder in (dest, cache):
        if folder.resolve() != folder or not folder.is_relative_to(work):
            raise ValueError(f"请使用工作目录内的普通文件夹：{folder}")
    weight = manifest["weight"]
    missing = {}
    for name, item in {**manifest["files"], weight["name"]: weight}.items():
        target = dest / name
        if Path(name).name != name or target.is_symlink():
            raise ValueError(f"底座文件路径异常：{name}")
        if not target.exists():
            missing[name] = item
        elif not target.is_file() or not matches(target, item):
            raise ValueError(f"底座文件与指定版本不同，请先备份并移走：{target}")
    if not missing:
        print(f"底座已校验，跳过下载：{dest}")
        return

    parts = manifest["parts"] if weight["name"] in missing else manifest["parts"][:1]
    dest.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(part):
        path = cache / part["name"]
        receive(work, "base", {**part, "release": manifest["release"]}, target=path)
        return path

    with ThreadPoolExecutor(max_workers=3) as pool:
        archives = list(pool.map(fetch, parts))
    # 校验完整文件后再写入目标位置。中断时保留已校验的分卷。
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        with ZipFile(archives[0]) as first:
            for name in manifest["files"]:
                if name in missing:
                    with first.open(name) as source, (stage / name).open("xb") as out:
                        shutil.copyfileobj(source, out, 1024 * 1024)
        if weight["name"] in missing:
            print("正在合并并校验底座权重…", flush=True)
            with (stage / weight["name"]).open("xb") as out:
                for path in archives:
                    with ZipFile(path) as z, z.open("weights.bin") as source:
                        shutil.copyfileobj(source, out, 1024 * 1024)
        for name, item in missing.items():
            if not matches(stage / name, item):
                raise ValueError(f"底座文件校验失败：{name}")
        for name in missing:
            if (dest / name).exists():
                raise ValueError(f"目标已存在，请避免并行安装：{name}")
            (stage / name).rename(dest / name)
    for path in archives:
        path.unlink()
    print(f"底座安装完成：{dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/finetune", help="训练工作目录")
    try:
        manifest = json.loads(Path(__file__).with_name("base-model-files.json").read_bytes())
        install(parser.parse_args().work.expanduser().resolve(), manifest)
    except (OSError, HTTPException, BadZipFile, KeyError, ValueError) as exc:
        sys.exit(f"底座安装失败：{exc}")
