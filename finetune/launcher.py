"""共享训练流程，每组使用独立进程释放显存。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.prepare_data import DIGEST, HERE, ROOT, configure, digest, require

REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
AUTODL_WORK = Path("/root/autodl-tmp/project3-lora")
BASE_FILES = {
    "config.json": "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
}
# 原 RTX 3090 实验的微批次上限。训练器遇到多样本 OOM 会缩小分桶并重试。
CAPS = {"text": 8, "4096": 1, "6144": 4, "8192": 1, "12288": 1, "long": 1}


def worker(arm, base, work, full, single, backend, resume):
    configure(base, work)
    import torch

    from finetune.training.common.batching import epoch
    from finetune.training.common.runtime import setup

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要支持 BF16 的 NVIDIA GPU")
    torch.cuda.set_per_process_memory_fraction(0.935)
    if arm == "standard":
        from finetune.training.common.dataset import Dataset
        from finetune.training.standard.train import train

        ds = Dataset("samples")
    else:
        from finetune.training.consistency.audit import dataset
        from finetune.training.consistency.train import train

        ds = dataset()
    require(ds.meta["sha256"] == DIGEST and not ds.meta["preview"], "训练集不匹配")
    require(epoch(ds.sizes) == json.loads(Path("order.json").read_bytes()), "准备阶段的顺序与训练顺序不同")
    limits = {key: 1 if single else n for key, n in CAPS.items()}
    identity = {
        "weights": {p.name: digest(p) for p in sorted(base.glob("*.safetensors"))},
        "sizes": digest(work / "training_standard/samples-sizes.json"),
        "audit": digest(work / "training_consistency/audit.json") if arm == "consistency" else None,
    }
    train(
        ds,
        *setup(backend=backend),
        limits=limits,
        stop_at=None if full else 250,
        resume=resume,
        identity=identity,
    )
    dest = Path(f"training_{arm}") / arm
    saved = dest / ("epoch-1" if full else "step-0250") / "adapter_model.safetensors"
    require(saved.stat().st_size > 0, "未保存权重")
    step = json.loads((dest / "steps.jsonl").read_bytes().splitlines()[249])
    require(step["step"] == 250 and step["seen"] == 4000, "第 250 步计数异常")
    if arm == "consistency":
        require(step["paired_seen"] == 1330 and step["views"] == 5330, "配对计数异常")
    print("训练完成", saved.resolve())


def main(default_work, *, cloud):
    # PowerShell redirection and legacy Windows consoles may use a narrow encoding.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="AutoDL 云端单卡训练" if cloud else "本地单卡训练")
    parser.add_argument("--work", type=Path, default=default_work, help="数据、缓存和训练输出目录")
    parser.add_argument("--base", type=Path, help="本地 Transformers 底座目录，默认 WORK/base")
    parser.add_argument("--data", type=Path, help="5 个 ZIP 所在目录")
    parser.add_argument("--mode", choices=["both", "standard", "consistency"], default="both")
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "fla"],
        default="auto",
        help="线性注意力后端，默认优先 FLA，无法使用时回退到 PyTorch",
    )
    parser.add_argument("--check-backend", action="store_true", help="仅测试小型 BF16 注意力层，不下载或训练")
    parser.add_argument(
        "--download", action="store_true", help="补齐发布数据，并在未指定 --base 时下载指定版本底座"
    )
    parser.add_argument("--prepare-only", action="store_true", help="只在 CPU 上准备两组数据")
    parser.add_argument("--single", action="store_true", help="每个微批次仅一条，保持有效批量 16")
    parser.add_argument("--full", action="store_true", help="运行完整 492 步，默认在第 250 步保存后停止")
    parser.add_argument("--resume", action="store_true", help="恢复最近的训练断点，跳过已达到目标步数的组")
    parser.add_argument("--dry-run", action="store_true", help="仅打印执行计划，无下载或写入")
    args = parser.parse_args()
    if args.resume and (args.prepare_only or args.check_backend):
        parser.error("--resume 仅用于正式训练")
    work = args.work.expanduser().resolve()
    base = (args.base or work / "base").expanduser().resolve()
    data = (args.data or ROOT / "datasets/training").expanduser().resolve()
    arms = ("standard", "consistency") if args.mode == "both" else (args.mode,)
    if args.prepare_only:
        arms = ()
    if args.check_backend and not args.dry_run:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from finetune.core.backend import select_backend

        select_backend(args.backend)
        return
    print("工作目录", work, "\n底座", base, "\n训练分卷", data)
    if arms:
        print("线性注意力后端策略", args.backend)
    recovering = set()
    for arm in arms:
        dest = work / f"training_{arm}" / arm
        if args.resume and dest.exists():
            if not (dest / "resume.pt").is_file():
                parser.error(
                    f"{dest} 缺少 resume.pt，仅有 Adapter 无法断点续训，请保留原目录并使用新的 --work"
                )
            recovering.add(arm)
            print(f"{arm} 续训断点", dest / "resume.pt")
        elif dest.exists() and not args.dry_run:
            parser.error(f"已有输出 {dest}，续训请用 --resume，重新训练请指定新 --work")
    if args.resume and not recovering:
        parser.error("未找到所选组的断点，请检查 --mode 和 --work。首次训练请去掉 --resume")
    print("CPU 预处理", " → ".join(arms) or "仅准备数据", "停止步数", 492 if args.full else 250, flush=True)
    if args.dry_run:
        return
    if cloud and work == default_work and not work.parent.is_dir():
        parser.error("未找到 AutoDL 数据盘，请在实例中运行或指定 --work")
    if args.resume and "consistency" in recovering and "standard" in arms and "standard" not in recovering:
        parser.error("当前工作目录缺少普通微调断点，请检查 --work")
    if arms == ("consistency",) and not (work / "training_standard/standard/step-0250/adapter_model.safetensors").is_file():
        parser.error("请在同一工作目录先完成普通微调")
    if args.download:
        if not args.data:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/download_datasets.py"), "training"], check=True
            )
        if not (ROOT / "datasets/evaluation/papers.json").is_file() and not any(
            ROOT.glob("02-*/papers.json")
        ):
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/download_datasets.py"), "evaluation"], check=True
            )
        if not args.base:
            downloader = ROOT / "scripts/download_base.py"
            manifest = downloader.with_name("base-model-files.json")
            if downloader.is_file() and manifest.is_file():
                require(json.loads(manifest.read_bytes())["revision"] == REVISION, "底座下载清单版本不符")
                subprocess.run([sys.executable, str(downloader), "--work", str(work)], check=True)
            else:
                # 缺少分卷下载脚本或清单时，从 Hugging Face 获取同一版本的底座。
                from huggingface_hub import snapshot_download

                snapshot_download("Qwen/Qwen3.5-2B", revision=REVISION, local_dir=base)
    for name, expected in BASE_FILES.items():
        require(
            (base / name).is_file() and digest(base / name) == expected, f"基座缺失或版本不符 {base / name}"
        )
    if arms:
        require(any(base.glob("*.safetensors")), "缺少基座模型权重")
        import torch

        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "训练需要支持 BF16 的 NVIDIA GPU"
        )
        gpu = torch.cuda.get_device_properties(0)
        print(gpu.name, round(gpu.total_memory / 2**30, 1), "GiB，建议显存 ≥16GB")
    work.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="3",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONUTF8="1",
    )

    def run(name, *command):
        path = work / (name + ".log")
        print("日志", path, flush=True)
        with path.open("a", encoding="utf-8") as log:
            with subprocess.Popen(
                [sys.executable, "-u", *command],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if child.wait():
                    raise SystemExit(f"{name} 失败，请查看 {path}")

    from filelock import FileLock

    with FileLock(str(work / ".training.lock"), timeout=0):
        if not all(
            (work / p).is_file()
            for p in [
                "order.json",
                "samples.jsonl",
                "training_standard/samples.json",
                "training_standard/samples-sizes.json",
                "training_consistency/audit.json",
            ]
        ):
            run("prepare", HERE / "prepare_data.py", "--work", work, "--base", base, "--data", data)
        for arm in arms:
            run(
                arm,
                Path(__file__).resolve(),
                arm,
                base,
                work,
                str(int(args.full)),
                str(int(args.single)),
                args.backend,
                str(int(arm in recovering)),
            )


if __name__ == "__main__":
    from filelock import FileLock

    arm, base, work, full, single, backend, resume = sys.argv[1:]
    with FileLock(str(Path(work) / ".worker.lock"), timeout=0):
        worker(arm, Path(base), Path(work), bool(int(full)), bool(int(single)), backend, bool(int(resume)))
