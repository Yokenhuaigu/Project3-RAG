# Project3-RAG · 知序 RAG

知序 RAG 是一个本地科研文献问答工作台。导入论文 PDF 后，可以按课题提问，查看回答引用的原文和页面。项目同时提供 Qwen3.5-2B 的 LoRA 微调与评测流程。

## 快速开始

请在项目根目录执行命令。首次安装需要联网。工作台和微调都使用 Python 3.13，依赖分别安装在 `.venv` 和 `.venv-lora` 中。

| 任务 | 操作 |
|---|---|
| 运行 Windows 工作台 | 按[工作台使用说明](docs/知序RAG使用说明.md)准备 Python 3.13 和 Node.js，预留至少 45 GB 可用空间。运行 `setup.ps1` 安装依赖、构建前端并下载模型和数据集。 |
| 复现微调实验 | Windows 可单独运行 `.\setup.ps1 -InstallLora` 安装微调依赖。Linux 和 AutoDL 见[微调复现手册](finetune/README.md)第 1 节。启动训练时添加 `--download`，自动准备训练集、评测集和底座。 |

工作台安装完成后，双击 `启动科研工作台.cmd`，在浏览器打开 [本地工作台](http://127.0.0.1:8765)。

## 项目与数据

微调训练集共包含 7,864 条基于真实检索结果构建的样本，覆盖证据完整、证据不足、部分证据缺失及证据换页等场景。

[项目介绍](项目介绍.md) · [项目测评说明](项目测评说明.md) · [目录说明](目录说明.md)

- [微调训练集（7,864 条）](01-微调训练集-7864条/使用说明.md)的 5 个 ZIP 分卷保存在 `datasets/training/`，需要查看样本时再解压。
- [科研 PDF 问答评测集（60 题）](02-科研PDF问答评测集-60题/使用说明.md)的论文、题目和评分标注保存在 `datasets/evaluation/`，固定检索结果和对应页图位于其 `retrieval/` 子目录。

## 微调实验复现

本地或 AutoDL 的数据准备、训练、评测和评分步骤见[微调复现手册](finetune/README.md)。原始实验指标见[项目测评说明第 4 节](项目测评说明.md)。

完成两组训练后，依次运行 `finetune/evaluate.py` 和 `finetune/compare.py`。默认评测使用本次训练第 250 步的两组 LoRA 权重。原始实验对照资料可按微调手册第 8 节另行下载。

完整安装会下载 [Qwen3.5-2B 底座](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/qwen35-2b-v1) 至 `output/finetune/base/`。已安装工作台时，可用 `.\setup.ps1 -DownloadBase` 单独补齐底座。
