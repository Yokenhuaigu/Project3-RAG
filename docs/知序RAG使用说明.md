# 知序 RAG 使用说明

## 安装

1. 在 Windows 上安装 64 位 Python 3.13、Node.js 22.12 或更新的 22.x 版本，以及支持 CUDA 12.8 的 NVIDIA 显卡驱动。安装 Python 时勾选加入 PATH，或启用 Python Launcher。
2. 将源码包完整解压到可写的本地文件夹。建议为模型、安装缓存和软件依赖预留至少 25 GB 空间。运行工作台无需训练集和评测集。
3. 进入包含 `setup.ps1` 的文件夹，在资源管理器地址栏输入 `powershell` 并按 Enter，执行以下命令。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

脚本创建 Python 虚拟环境，安装 Python、PyTorch 和前端依赖，构建前端，再从 [GitHub Release v1.0.0](https://github.com/LatentFoxDev/1219rag/releases/tag/v1.0.0) 逐卷下载模型和推理运行库。首次模型下载约 7.8 GB，软件依赖另计。脚本核对 SHA-256，只将模型和运行库写入项目的 `models` 目录。看到“安装完成”后即可启动。

## 下载与重试

- 下载需要能访问 GitHub 和 Release 文件。私有仓库需要有读取权限的账号，脚本可读取当前 PowerShell 环境中的 `GH_TOKEN` 或 `GITHUB_TOKEN`。浏览器登录状态不会自动传给脚本。若出现 401、403 或 404，请核对访问权限、令牌和下载限制。
- 网络中断后，在同一目录重新执行安装命令。脚本会跳过已校验的模型，尝试从 `.model-release` 中保留的进度续传。校验失败的分卷会重新下载，成功解压的分卷会自动清理。
- 已有完整 `models` 目录时，脚本会先校验已有文件。修复个别损坏或缺失的文件时，只下载涉及的分卷。

## 完整启动

双击 `启动科研工作台.cmd`，待终端提示服务就绪后，打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。保持终端运行，按 Ctrl+C 停止服务。

工作台默认使用一致性微调。显存紧张时，回答模型会使用 CPU，图文重排仍使用 NVIDIA 显卡。

## 问答

1. 新建或选择课题。
2. 在资料库上传带文字层的 PDF。
3. 进入检索问答，输入文字问题并按 Enter。首次查询新 PDF 时会逐页建立视觉索引。
4. 点击回答中的引用，可查看对应原文或 PDF 原页。

课题和对话保存在本机项目的 `data` 目录。可在课题菜单载入 Hybrid-Recast 示例，示例内置的是公开论文的整理材料。需要演示整页图表检索时，先上传对应 PDF。
