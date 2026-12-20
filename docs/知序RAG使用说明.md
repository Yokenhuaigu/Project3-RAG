# 知序 RAG 使用说明

## 安装

1. 在 Windows 上安装 64 位 Python 3.13、Node.js 22.12 或更新的 22.x 版本，以及支持 CUDA 12.8 的 NVIDIA 显卡驱动。安装 Python 时勾选加入 PATH，或启用 Python Launcher。
2. 将项目放在可写的本地文件夹中。如果下载的是源码 ZIP，请先完整解压。建议为依赖、模型、数据集和安装缓存预留至少 35 GB 空间。
3. 进入包含 `setup.ps1` 的文件夹，在资源管理器地址栏输入 `powershell` 并按 Enter，执行以下命令。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

运行一次即可按顺序完成以下四步。模型和数据集首次合计下载约 11.6 GB，软件依赖另计。

| 步骤 | 内容 | 项目内保存位置 |
|---|---|---|
| 1 | 创建 Python 虚拟环境，安装 Python、PyTorch 和前端依赖，构建前端 | `.venv`、`frontend` |
| 2 | 从 [模型 Release](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/v1.0.0) 下载模型和推理运行库，校验并解压 | `models` |
| 3 | 从 [训练集 Release](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/datasets-v1) 下载 7,864 条样本及页图，保留 5 个 ZIP 分卷和校验清单 | `datasets\training` |
| 4 | 下载 60 道评测题、10 篇 PDF 论文和评分标注，保留原始文件结构 | `datasets\evaluation` |

两个数据集只下载和校验，不解压。四步全部完成后，终端显示“安装完成”。

## 下载与重试

- 模型和训练集通过 GitHub Release 的 HTTPS 直链下载。评测集从 `raw.githubusercontent.com` 按文件下载。三者均可匿名访问。
- 网络中断后，在同一目录重新执行安装命令。脚本会跳过已校验的模型，尝试从 `.model-release` 中保留的进度续传。校验失败的分卷会重新下载，成功解压的分卷会自动清理。
- 已有完整 `models` 目录时，脚本会先校验已有文件。修复个别损坏或缺失的文件时，只下载涉及的分卷。

## 仅下载数据集

完整安装已包含两个数据集。需要单独下载或补齐数据时，可在项目目录使用以下命令，跳过依赖和模型安装。

下载 7,864 条训练样本及页图的压缩包，约 3.5 GiB。5 个 ZIP 分卷和 `SHA256SUMS.txt` 保存在 `datasets\training\`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -DownloadDataset
```

下载 60 道科研 PDF 评测题、10 篇论文及标注，约 10 MB。文件按仓库原始目录结构保存在 `datasets\evaluation\`。已随仓库下载评测集时可跳过。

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
