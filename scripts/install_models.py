"""按固定的 GitHub Release 清单安装工作台模型。"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import requests

ROOT = Path(__file__).resolve().parents[1]
ASSETS = "https://api.github.com/repos/LatentFoxDev/1219rag/releases/assets"
MARKER = ".research-agent-quantized.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def valid(path, expected):
    if not path.is_file() or path.is_symlink():
        return False
    if path.name != MARKER:
        return digest(path) == expected
    # 重排校验器会按本机文件系统刷新时间，其他字段仍须匹配。
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in data["weights"].values():
            record.pop("mtime_ns", None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == expected
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def transfer(asset, archive):
    headers = {"Accept": "application/octet-stream", "Accept-Encoding": "identity"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    offset = archive.stat().st_size if archive.exists() else 0
    if offset >= asset["size"]:
        return
    # GitHub API 返回临时下载地址。只向实际文件服务器发送 Range。
    with requests.get(f"{ASSETS}/{asset['id']}", headers=headers, stream=True,
                      allow_redirects=False, timeout=(15, 60)) as response:
        if response.status_code in (401, 403, 404):
            raise RuntimeError(f"GitHub 返回 {response.status_code}。请检查仓库下载权限、令牌或访问频率。")
        response.raise_for_status()
        if response.is_redirect:
            url = response.headers["Location"]
            if not url.startswith("https://"):
                raise RuntimeError("GitHub 返回的下载地址无效。")
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as source:
                write_archive(source, asset, archive, offset)
        else:
            write_archive(response, asset, archive, 0)


def write_archive(response, asset, archive, offset):
    response.raise_for_status()
    if response.status_code == 200:
        offset = 0
    elif response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
        f"bytes {offset}-"
    ):
        raise RuntimeError("服务器返回的续传位置无效，请重新执行安装。")
    previous = 0
    with archive.open("ab" if offset else "wb") as stream:
        for chunk in response.iter_content(1024 * 1024):
            stream.write(chunk)
            if time.monotonic() - previous >= 5:
                previous = time.monotonic()
                print(f"{asset['name']}  {stream.tell() / asset['size']:.1%}", flush=True)


def download(asset, archive):
    for attempt in range(3):
        try:
            transfer(asset, archive)
            if archive.stat().st_size >= asset["size"]:
                if archive.stat().st_size == asset["size"] and "sha256:" + digest(archive) == asset["digest"]:
                    return
                archive.unlink()
                print("分卷校验失败，已清除损坏的下载。", flush=True)
        except requests.RequestException:
            print("下载中断，请检查网络或代理设置。", flush=True)
        if attempt < 2:
            print("正在重试下载…", flush=True)
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"{asset['name']} 下载或校验失败，请重新执行安装。")


def install(root, assets):
    models = root / "models"
    cache = root / ".model-release"
    if models.is_symlink() or models.is_junction() or cache.is_symlink() or cache.is_junction():
        raise RuntimeError("请使用项目内的普通目录存放模型和下载缓存。")
    for asset in assets:
        missing = []
        for name, expected in asset["files"].items():
            target = models / name
            if not target.resolve().is_relative_to(models.resolve()):
                raise RuntimeError("模型文件路径超出项目目录。")
            if not valid(target, expected):
                missing.append(name)
        if not missing:
            print(f"{asset['name']} 对应文件已校验，跳过下载。", flush=True)
            continue
        cache.mkdir(exist_ok=True)
        archive = cache / (asset["name"] + ".part")
        if archive.is_symlink() or (archive.exists() and archive.stat().st_nlink > 1):
            raise RuntimeError("下载缓存文件路径异常。")
        print(f"正在获取 {asset['name']}，需安装 {len(missing)} 个文件。", flush=True)
        download(asset, archive)
        with ZipFile(archive) as zipped, TemporaryDirectory(dir=cache) as staging:
            for name in missing:
                target = models / name
                temporary = Path(staging) / target.name
                with zipped.open("1219rag/models/" + name) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if not valid(temporary, asset["files"][name]):
                    raise RuntimeError(f"解压后校验失败：{name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(target)
        archive.unlink()
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()
    print("模型及推理运行库校验完成。")


if __name__ == "__main__":
    try:
        install(ROOT, json.loads(Path(__file__).with_name("model-files.json").read_text(encoding="utf-8")))
    except (OSError, BadZipFile, RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f"模型安装失败：{exc}")
