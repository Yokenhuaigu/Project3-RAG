# Qwen3.5-2B LoRA 微调手册

**建议显卡显存 ≥16GB，24GB 更宽裕。** 本地和租卡均使用单张支持 BF16 的 NVIDIA GPU。CPU 可以准备数据。原实验在 RTX 3090 上使用 FLA，前 250 步最大预留显存约 14.49 GiB。原生 PyTorch 的速度和显存占用可能不同，尚未在 16GB 显卡上验证完整训练。16GB 卡建议先关闭其他占显存的程序，并使用下文的 `--single`。

| 训练方式 | 启动脚本 | 默认工作目录 |
|---|---|---|
| 原生 Windows、Linux 或 WSL2 | [train_local.py](train_local.py) | 项目根目录下的 output/finetune |
| AutoDL 租卡实例 | [train_autodl.py](train_autodl.py) | /root/autodl-tmp/project3-lora |

两种入口都能运行普通微调（`standard`）和一致性微调（`consistency`）。以下命令从项目根目录执行。Windows 可以直接用 PowerShell，无需安装 WSL2、FLA 或 Triton。

只复现微调时，直接安装第 1 节的环境即可，无需运行工作台的 `setup.ps1`。训练脚本会调用 [prepare_data.py](prepare_data.py) 处理训练集，评测脚本会准备原序、乱序输入。复现仓库指标时使用默认的第 250 步权重。

| 目标 | 依次执行 |
|---|---|
| 全部在本地完成 | 第 1、2、6、7 节 |
| 全部在 AutoDL 完成 | 第 3 节准备实例，第 1 节安装环境，再按第 3、6、7 节运行 |
| 本地预处理、云端训练 | 第 2 节末尾的 `--prepare-only`，手动上传工作目录，再按第 3 节启动并省略 `--download` |
| 用已有 LoRA 评测 | 第 1、6、7 节，指定底座和两组 Adapter 路径 |

[微调源码结构与测试](training/README.md)介绍了两种训练方式共用的模块。手动上传时请保留整个 `finetune/` 源码目录及其子目录结构。

## 1. 准备环境

使用 Python 3.13 和支持 CUDA 12.8 的 NVIDIA 驱动，建议至少留 40 GB 可用磁盘。选择对应平台的一组命令。租卡用户先按第 3 节准备实例和项目，再在实例终端执行 Linux 命令。

### 原生 Windows（PowerShell）

可在项目根目录运行 `.\setup.ps1 -InstallLora`，创建独立的 `.venv-lora` 并安装微调依赖。完成后只需执行下方最后一行检查计算后端。该选项不下载模型和数据集，也不更改工作台环境。

手动安装时依次执行以下命令。

```powershell
nvidia-smi
py -3.13 -m venv .venv-lora
.\.venv-lora\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-lora\Scripts\python.exe -m pip install -r finetune\requirements.txt
.\.venv-lora\Scripts\python.exe finetune\train_local.py --check-backend
```

这里直接使用虚拟环境中的 Python，无需修改 PowerShell 执行策略。路径包含空格时请加双引号。

### Linux、WSL2 或 AutoDL（Bash）

```bash
nvidia-smi
python3.13 -m venv --system-site-packages .venv-lora
source .venv-lora/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt
# 可选。要沿用原实验加速方式，建议安装此版本
python -m pip install fla-core==0.5.2
python finetune/train_local.py --check-backend
```

### 自动选择计算后端

默认 `--backend auto` 会在每组训练初始化时尝试 FLA，并用小型 Qwen3.5 线性注意力层检查 BF16 前向和反向计算。如果 FLA 缺失或自检失败，脚本会报告原因并测试 Transformers 自带的 PyTorch 实现。遇到 CUDA 显存不足时直接报错。正式训练中途不会切换后端。

- `--check-backend` 可在下载前单独自检，不读取数据或加载完整模型。自检通过仅代表小型算子可运行。
- `--backend torch` 强制使用原生 PyTorch。`--backend fla` 要求 FLA 可用，失败时停止。做严格对照时，建议两组使用相同后端，并查看 standard.log 和 consistency.log 中的实际选择。
- 后端选择保留原始 BF16、LoRA 注入层、随机种子、学习率计划、样本顺序和 KL 权重。不同实现的浮点结果可能略有差异。

## 2. 本地显卡训练

先检查路径，再启动。默认顺序为 CPU 预处理、普通微调、一致性微调。两组各自从同一底座初始化。

**Windows PowerShell**

```powershell
.\.venv-lora\Scripts\python.exe finetune\train_local.py --dry-run
.\.venv-lora\Scripts\python.exe finetune\train_local.py --download
```

**Linux 或 WSL2**

```bash
python finetune/train_local.py --dry-run
python finetune/train_local.py --download
```

两种操作系统都可以在启动命令末尾添加 `--single`，减少单次送入显卡的样本数，有效批量仍为 16。后续示例使用已激活环境的 `python`，Windows 用户可将其替换为 `.\.venv-lora\Scripts\python.exe`。

```bash
python finetune/train_local.py --download --single
```

本地只做 CPU 准备时，安装上述依赖即可，无需运行 GPU 检查命令。执行以下命令后，可把工作目录整体传到云端的默认工作目录，确保 samples.jsonl 直接位于该目录下，再省略云端命令中的 `--download`。在云端只需有项目代码、完整工作目录和训练环境。

```bash
python finetune/train_local.py --download --prepare-only
```

## 3. AutoDL 租卡训练

1. 在 AutoDL 控制台租用单卡实例，选择显存至少 16GB 的 GPU，推荐 24GB。优先选 Python 3.13、PyTorch 2.8、CUDA 12.8 镜像。
2. 将项目放入 `/root/autodl-tmp/Project3-RAG`。上传 `finetune/`、`scripts/download_datasets.py` 和 `scripts/dataset-files.json`，保留相对路径。从头训练时可省略 `finetune/reference/`。若同时在云端评测和评分，请一并上传 `datasets/evaluation/` 中的 `papers.json`、`judgments.jsonl` 和整个 `retrieval/`。仅训练时只需其中的 `papers.json` 用于排除评测论文。
3. 打开 JupyterLab 终端，进入项目，按照第 1 节安装环境。建议在 tmux 中启动训练，SSH 断开后可用 tmux attach -t lora 回到会话。

```bash
cd /root/autodl-tmp/Project3-RAG
tmux new -s lora
# 在新会话里执行
cd /root/autodl-tmp/Project3-RAG
source .venv-lora/bin/activate
python finetune/train_autodl.py --dry-run
python finetune/train_autodl.py --download
```

16GB 卡可以在最后一条命令末尾加 `--single`。按 Ctrl+B 再按 D 可离开会话。若镜像没有 tmux，也可在已激活环境的终端改用以下命令，不要同时启动两次。

```bash
nohup python -u finetune/train_autodl.py --download > /root/autodl-tmp/lora-console.log 2>&1 &
tail -f /root/autodl-tmp/lora-console.log
```

训练结束后，确认两组权重齐全。如果计划在云端评测，先按第 6 节运行评测再关机。以下归档用于个人备份，包含运行路径、日志和断点。跨机器续训还需保留预处理文件和底座，详见第 5.1 节。对外分享时只选取必要文件，检查 Adapter 配置中的底座路径，排除环境文件、凭据及运行记录。

```bash
cd /root/autodl-tmp/project3-lora
tar -czf ../lora-results.tar.gz training_standard/standard training_consistency/consistency order.json standard.log consistency.log
sha256sum ../lora-results.tar.gz
```

从 JupyterLab 下载 /root/autodl-tmp/lora-results.tar.gz，核对本地 SHA-256 后在控制台关机，避免继续计费。脚本不会自动租卡或关机。

## 4. 下载与离线使用

`--download` 会复用已经校验的训练分卷和底座。完整仓库从 [GitHub Release](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/qwen35-2b-v1) 下载并还原 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)，固定版本为 `15852e8c16360a2fea060d615a32b45270f8a8fc`，原始许可为 Apache-2.0。训练和评测使用 Transformers 格式。工作台的 GGUF 文件不能用作训练底座。

完整运行 `setup.ps1` 已包含底座。单独获取时在 Windows 上运行 `.\setup.ps1 -DownloadBase`，或在任一平台运行 `python scripts/download_base.py`。默认位置为 `output/finetune/base/`。云端可用 `python scripts/download_base.py --work /root/autodl-tmp/project3-lora`。不要将底座目录随实验输出一起删除。

手动上传 AutoDL 时请一并上传 `scripts/download_base.py` 和 `scripts/base-model-files.json`，缺少这两个文件的精简环境将通过 Hugging Face 获取同一版本的底座。

如果不方便在线下载，提前准备完整 Transformers 底座、datasets/training 中的 5 个 ZIP 和原评测集 papers.json。可用下列方式指定路径，云端同样支持这些选项。

```bash
python finetune/train_local.py --base /path/to/Qwen3.5-2B --data /path/to/zip_folder --work /path/to/new_run
```

只检查数据时执行 `python finetune/prepare_data.py --check-only`。该命令不解压到磁盘，也不加载模型。首次正式准备会校验三个来源及引用关系、生成共享数据、统计 Token 长度和训练顺序，并验证 2620 个乱序配对。一致性微调组训练时动态构造乱序输入。两组共用同一份数据及页图，无需单独执行显存压测。

## 5. 训练方式、输出与验收

- 默认执行两组。也可先用 `--mode standard`，完成后用 `--mode consistency`。一致性微调读取普通微调生成的顺序与配置，两个命令需保持相同工作目录、底座路径、GPU 型号和微批次策略。
- 默认保持 492 步的学习率计划，保存第 250 步权重后停止。完整一轮加 `--full`。每 50 步保存一次 Adapter。优化器采用 AdamW、学习率 8e-5、预热 25 步、LoRA 秩 16、alpha 32、dropout 0.05。
- 默认采用原 RTX 3090 分桶上限。若多条样本同时计算时显存不足，训练器会缩小微批次重试。单条仍超出显存时请释放显存或换更大显卡。程序不会自动删减页图或截断证据。
- 工作目录里的 prepare.log、standard.log、consistency.log 记录各阶段输出。已准备好的数据可复用。首次训练无需添加续训参数，已有训练输出默认受到保护。重新做对照实验请指定新的 `--work`。
- 普通微调权重位于 `training_standard/standard/step-0250/`，一致性权重位于 `training_consistency/consistency/step-0250/`。两边都应有 adapter_config.json 和 adapter_model.safetensors。对应组的 steps.jsonl 第 250 行应显示 seen=4000，一致性微调另有 paired_seen=1330、views=5330。训练完成后还需要独立评测才能验证问答效果。

### 5.1 中断后继续训练

确认上一次训练进程已经退出，在原训练命令末尾加 `--resume`。保留原来的 `--mode`、`--work`、`--base`、`--backend`、`--single` 等选项。已经下载好数据和模型时可以省略 `--download`。以下示例采用默认目录和两组顺序训练。

| 环境 | 续训命令 |
|---|---|
| Windows PowerShell | `.\.venv-lora\Scripts\python.exe finetune\train_local.py --resume` |
| Linux 或 WSL2 | `python finetune/train_local.py --resume` |
| AutoDL | `python finetune/train_autodl.py --resume` |

默认先运行普通微调，再运行一致性微调。已经达到目标步数的组会跳过训练，尚未启动的一致性微调组会从原始底座开始。如果只需续跑已经启动的一致性微调组，可用 `--mode consistency --resume`。若原来使用完整一轮的模式，请保留 `--full`。也可以在第 250 步后加 `--resume --full`，沿原来的学习率计划继续至第 492 步。

例如，AutoDL 上以单条微批次训练时中断，重新开机后执行以下命令。可先在末尾加 `--dry-run` 检查断点路径。

```bash
cd /root/autodl-tmp/Project3-RAG
source .venv-lora/bin/activate
python finetune/train_autodl.py --single --resume
```

**保留整个工作目录。** 请使用创建断点时的代码版本续训，新实验请指定新的 `--work`。已有 Adapter 可通过第 6 节的两个路径参数直接评测。

普通微调和一致性微调的最新断点分别位于 `training_standard/standard/resume.pt` 和 `training_consistency/consistency/resume.pt`。每组初始化后、第 10 步及其后每 10 步、完整一轮结束时保存。新断点先写临时文件，写完后再替换上一份。每 50 步导出的 Adapter 仍供评测使用。

断点保存 LoRA 参数、AdamW 状态、随机数状态、动态微批次上限、步数、样本和配对计数以及对应日志。若完成第 123 步后中断，最近的断点是第 120 步，恢复后从第 121 步开始重算。`steps.jsonl` 会同步回到第 120 步，控制台日志继续追加。统计时请使用 `steps.jsonl`。

续训会校验底座权重、实际计算后端、GPU 型号、数据、训练配置和样本顺序。请使用原工作目录和相同环境，避免同时运行多个训练进程。仅有 Adapter 时可以评测，断点续训还需要 `resume.pt`。若在创建初始断点前中断，请去掉 `--resume` 重新启动。请仅加载自己生成或可信来源的断点。

## 6. 统一评测

本地和云端共用 [evaluate.py](evaluate.py)。从项目根目录运行，使用第 1 节的环境。默认加载训练目录中的 Transformers 底座和第 250 步的两组 LoRA。无需重新检索论文、运行训练集预处理或启动工作台。

评测需要 `datasets/evaluation/retrieval/`。已有该目录可直接使用。Windows 可运行 `.\setup.ps1 -DownloadEvaluation`，各平台也可运行 `python scripts/download_datasets.py evaluation`。下载器会校验并解压[固定检索包](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/datasets-v2)。离线使用时可提前把压缩包放到 `datasets/evaluation/evaluation-retrieval.zip`，或复制解压后的目录。

| 环境 | 脚本自动查找的工作目录 |
|---|---|
| 本地 Windows、Linux、WSL2 | 项目下的 `output/finetune` |
| AutoDL | `/root/autodl-tmp/project3-lora` |

如果两个目录都存在模型，或训练时自定义了路径，请显式传入 `--work`。使用外部底座时传入与训练时一致的 `--base`。可先加 `--dry-run` 检查将要读取的路径和分组，脚本不会写入文件。默认自动选择 FLA 或原生 PyTorch，也可沿用训练时的 `--backend torch` 或 `--backend fla`。

### 运行全部五组

Windows PowerShell

```powershell
.\.venv-lora\Scripts\python.exe finetune\evaluate.py --dry-run
.\.venv-lora\Scripts\python.exe finetune\evaluate.py
```

Linux、WSL2 或 AutoDL

```bash
source .venv-lora/bin/activate
python finetune/evaluate.py --dry-run
python finetune/evaluate.py
```

AutoDL 上可在 tmux 会话里运行。评测结束后将默认结果目录打包到数据盘，在关机前下载。

```bash
cd /root/autodl-tmp/project3-lora
tar -czf ../lora-evaluation.tar.gz results
```

### 数据与模型选择

脚本先校验 `datasets/evaluation/retrieval/samples.jsonl` 的 SHA-256、题号和每条证据对应的页图。60 道题中有 50 道可答题和 10 道不可答题。每题的 8 条候选证据共用 136 张去重页图。乱序种子为 20261214，脚本同步调整页图、文本、引用编号和评分证据组，并校验逆置换及乱序文件摘要。

下列命令可按需选用。仅执行预处理时使用 CPU，无需模型或显卡。完整评测会自动执行相同的预处理。

```bash
python finetune/evaluate.py --prepare-only
python finetune/evaluate.py --model base
python finetune/evaluate.py --model standard
python finetune/evaluate.py --model consistency
```

| 模型选项 | 输入顺序 | 预测条数 |
|---|---|---:|
| base | 原序 | 60 |
| standard | 原序、乱序 | 120 |
| consistency | 原序、乱序 | 120 |
| all（默认） | 以上五组 | 300 |

若在另一台机器评测，复制原始底座和两个 Adapter 目录，按实际位置指定路径。请使用包含 `adapter_config.json` 和 `adapter_model.safetensors` 的目录。此入口使用 Transformers 和 PEFT，不加载 GGUF。

```bash
python finetune/evaluate.py --base /models/Qwen3.5-2B --standard-adapter /models/standard/step-0250 --consistency-adapter /models/consistency/step-0250 --out /results/step250
```

### 结果与续跑

所有组使用简洁提示词、图片在前、单图像素上限 458752、贪心生成和最多 320 个新词元。结果默认保存在工作目录的 `results/`，可用 `--out` 更改。

```text
results/
├── inputs/                   # shuffle.jsonl 和 mapping.json，复用原页图
├── base/original/
├── standard/original/
├── standard/shuffled/
├── consistency/original/
└── consistency/shuffled/
```

每组的 `predictions.jsonl` 保存 60 条逐题回答和引用，`metrics.json` 保存基础统计，`run-config.json` 记录输入、权重摘要、实际后端与推理参数。自动答案匹配使用词面和数值规则。完整答对、引全出处与双序交集的评定遵循[项目测评说明第 4 节](../项目测评说明.md)。

若中断，在原命令末尾追加 `--resume`。程序核对模型、后端、输入和运行参数，跳过已完成的组，从部分完成组的下一题继续。更换模型或重新评测时请指定新的 `--out`，避免混用结果。

## 7. 统一评分和结果对比

[compare.py](compare.py) 按 [Yokenhuaigu/Project3-RAG《项目测评说明》第 4 节](https://github.com/Yokenhuaigu/Project3-RAG/blob/main/项目测评说明.md) 生成两张对比表。评分使用 CPU，无需加载模型。使用第 1 节的 Python 环境即可。

### 第一步，生成逐题复核表

先完成全部五组评测。保留结果目录中的 inputs、各组的 predictions.jsonl 和 run-config.json。还需要 `datasets/evaluation/retrieval/` 和原始评测集的 `judgments.jsonl`。评分标注可以放在仓库的 02-科研PDF问答评测集-60题 目录或 datasets/evaluation 目录。数据准备见第 6 节。

| 运行场景 | 命令 |
|---|---|
| Windows PowerShell | `.\.venv-lora\Scripts\python.exe finetune\compare.py` |
| Linux、WSL2 或 AutoDL，已激活环境 | `python finetune/compare.py` |
| 评测时指定了 --work | `python finetune/compare.py --work /path/to/work` |
| 评测时指定了 --out，或从云端下载并解压结果 | `python finetune/compare.py --results /path/to/results` |

`--results` 指向同时包含 inputs、base、standard、consistency 的目录。脚本按题号核对每组的 60 条预测、原序和乱序映射、底座及运行设置。缺题或重复题号会停止汇总，先用第 6 节的 `--resume` 补齐中断的评测。

### 第二步，核对 review.csv

打开结果目录下的 `review.csv`。每行对应一个模型、顺序和题号，共 300 行。可以按列筛选，排序时请保持整行一起移动。脚本预填空输出、明确的结构化拒答以及与参考答案逐字相同的回答。请核对预填值并补齐空白。只编辑以下三列。

| 列名 | 填写规则 |
|---|---|
| 判定 | 按“评分项”列判断。符合填 1，不符合填 0。可答题只判答案完整性，引用另计。不可答题只判是否正确拒答。 |
| 引用修正 | 默认留空，沿用“自动覆盖”。若核对原文后需修正，可答题填 1 表示引全，0 表示未引全。 |
| 修正理由 | 修改引用判定时必填。记录所核对的论文、页码与支持要点，保留原始标注。 |

- 可答题须覆盖全部必答要点。允许同义改写，数字、单位、指标名、模型名和适用条件必须准确。回答缺少必要要点时填 0。
- 不可答题须明确说明证据不足。空回答、生成失败和编造结果均不能计为正确拒答。
- “引用页”显示该次回答中的编号及对应原论文物理页。例如 P2 在乱序后可能对应另一页。每个必要证据组至少命中一页，同组的可接受页用 / 分隔，不同组用 ｜ 分隔。跨页题须覆盖所有组。复核时结合模型输出、引用页和论文原文核实出处是否支持回答。
- JSON 可解析按评测输出能否通过项目回答结构校验统计。答案的语义判定独立记录。不要把推理阶段按词面和数字匹配的 answer_correct 直接当作完整答对。

保留原始列名、顺序和记录摘要，以 CSV UTF-8 格式保存并关闭文件。若中途暂停，保留已经填写的内容即可。

### 第三步，重新执行第一步的同一条命令

全部判定填写完毕后，脚本输出以下文件。重新执行会复用现有复核表，不需要再次推理。

| 文件 | 内容 |
|---|---|
| comparison.md | 底座与普通微调、普通微调与一致性微调两张对比表 |
| metrics.json | 两张表的结构化结果。双序平均答对率为 0 到 1 的小数，其余值为题数。 |
| detailed_scores.csv | 300 行评分明细，含题号、回答、标准要点、实际引用页、最终判定及引用修正记录 |

第一张表统计 JSON 可解析（60 题）、答案完整正确（50 题）、答对且引全出处（50 题）、正确拒答（10 题）。第二张表统计原序完整答对、乱序完整答对、双序平均答对率、两次都答对且引全出处、原序正确拒答和乱序正确拒答。

双序平均答对率对两种顺序等权平均。两次都答对且引全出处先分别筛选每种顺序中完整答对且引全的题号，再计算交集，分母保持 50。报告数值由本次预测与逐题判定计算。更换预测后请使用新的结果目录，保留原复核记录。

## 8. 原始实验对照资料（可选）

前 7 节使用本次训练的权重完成评测和评分。需要对照实验时，可下载原始权重重新评测。

`finetune/reference/` 保存普通微调和一致性微调前 250 步的训练统计、两组 Adapter 配置和评测运行配置。下载清单和文件摘要见 [reference-files.json](../scripts/reference-files.json)。第一条命令从 [LoRA 发布页](https://github.com/Yokenhuaigu/Project3-RAG/releases/tag/lora-v1) 下载并校验两组权重，分别保存为 `standard/` 和 `consistency/` 目录下的 `step-0250/adapter_model.safetensors`。请先按第 6 节准备评测集，将 `BASE_DIR` 替换为第 4 节指定版本的底座路径。

```bash
python scripts/download_reference.py
python finetune/evaluate.py --base BASE_DIR --standard-adapter finetune/reference/standard/step-0250 --consistency-adapter finetune/reference/consistency/step-0250 --out output/reference-eval
python finetune/compare.py --results output/reference-eval
```

如需查看训练统计和评测配置，可执行 `python scripts/download_reference.py --records`。

发布指标以[项目测评说明第 4 节](../项目测评说明.md)为准。
