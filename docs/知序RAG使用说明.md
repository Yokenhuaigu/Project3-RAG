# 知序 RAG 使用说明

## 安装

1. 在 Windows 上安装 64 位 Python 3.13、Node.js 22.12 或更新的 22.x 版本，以及支持 CUDA 12.8 的 NVIDIA 显卡驱动。安装 Python 时勾选加入 PATH，或启用 Python Launcher。
2. 将项目放在可写的本地文件夹中。如果下载的是源码 ZIP，请先完整解压。建议为依赖、模型、数据集和安装缓存预留至少 45 GB 空间。
3. 进入包含 `setup.ps1` 的文件夹，在资源管理器地址栏输入 `powershell` 并按 Enter，执行以下命令。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

运行一次即可按顺序完成以下四步。模型和数据集首次合计下载约 15.3 GB，软件依赖另计。

| 步骤 | 内容 | 项目内保存位置 |
|---|---|---|
| 1 | 创建 Python 虚拟环境，安装 Python、PyTorch 和前端依赖，构建前端 | `.venv`、`frontend` |
| 2 | 下载并校验[工作台模型及推理运行库](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/v1.0.0)和 [Qwen3.5-2B 底座](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/qwen35-2b-v1) | `models`、`output/finetune/base` |
| 3 | 从 [训练集 Release](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/datasets-v1) 下载微调训练集及页图，保留 5 个 ZIP 分卷和校验清单 | `datasets\training` |
| 4 | 准备 60 道评测题、10 篇 PDF 论文、评分标注和固定检索证据 | `datasets\evaluation` |

训练集保留 ZIP 分卷，评测集按原始文件逐项下载并校验。四步全部完成后，终端显示“安装完成”。

## 下载与重试

- 模型和训练集通过 GitHub Releases 下载。原始评测集从 `raw.githubusercontent.com` 按文件下载。固定检索包由 [datasets-v2](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/datasets-v2) 提供，离线准备方法见[微调手册第 6 节](../finetune/README.md)。
- 网络中断后，在同一目录重新执行安装命令。脚本会跳过已校验的模型，尝试从 `.model-release` 中保留的进度续传。校验失败的分卷会重新下载，成功解压的分卷会自动清理。
- 已有完整 `models` 目录时，脚本会先校验已有文件。修复个别损坏或缺失的文件时，只下载涉及的分卷。

## 仅下载训练和评测底座

已安装工作台的用户可以单独下载底座，无需重装依赖。工作台仍默认使用一致性微调 GGUF。第 250 步 LoRA 对照权重按[微调手册第 8 节](../finetune/README.md)单独获取。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -DownloadBase
```

24 个分卷共约 3.66 GB，合并后约 4.57 GB。请为安装过程预留至少 9 GB 空间。中断后重新执行同一命令，脚本会复用已校验的分卷，安装成功后清理分卷。删除 `output/finetune/base/` 会移除底座。

## 仅下载数据集

完整安装已包含两个数据集。需要单独下载或补齐数据时，可在项目目录使用以下命令，跳过依赖和模型安装。

微调训练集共包含 7,864 条基于真实检索结果构建的样本，覆盖证据完整、证据不足、部分证据缺失及证据换页等场景。[训练集说明](../01-微调训练集-7864条/使用说明.md)介绍了分卷解压和文件校验方法。样本及页图的压缩包共约 3.5 GiB。5 个 ZIP 分卷和 `SHA256SUMS.txt` 保存在 `datasets\training\`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -DownloadDataset
```

下载 60 道科研 PDF 评测题、10 篇论文及标注，约 10 MB。另校验约 48 MB 的固定检索包，并解压到 `datasets\evaluation\retrieval\`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -DownloadEvaluation
```

同时下载两套数据时，可在同一条命令中加上两个选项。网络中断后重新执行原命令即可续传，已通过 SHA-256 校验的文件会自动跳过。若已有同名文件与清单不符，先将它移出下载目录再重试。

## 完整启动

双击 `启动科研工作台.cmd`，待终端提示服务就绪后，打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。保持终端运行，按 Ctrl+C 停止服务。

工作台默认使用一致性微调。显存紧张时，回答模型会使用 CPU，图文重排仍使用 NVIDIA 显卡。

## 问答

1. 新建或选择课题。
2. 在资料库上传带文字层的 PDF。
3. 进入检索问答，输入文字问题并按 Enter。首次查询新 PDF 时会逐页建立视觉索引。
4. 点击回答中的引用，可查看对应原文或 PDF 原页。

课题和对话保存在本机项目的 `data` 目录。可在课题菜单载入 Hybrid-Recast 示例，示例内置的是公开论文的整理材料。需要演示整页图表检索时，先上传对应 PDF。
