param(
    [switch]$DownloadDataset,
    [switch]$DownloadEvaluation
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if ($DownloadDataset -or $DownloadEvaluation) {
        $options = @()
        if ($DownloadDataset) { $options += 'training' }
        if ($DownloadEvaluation) { $options += 'evaluation' }
        if (Test-Path -LiteralPath '.venv\Scripts\python.exe') {
            & '.\.venv\Scripts\python.exe' -m scripts.download_datasets @options
        } elseif (Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Where-Object Source -NotLike '*\WindowsApps\*') {
            & python -m scripts.download_datasets @options
        } else {
            & py -3.13 -m scripts.download_datasets @options
        }
        if ($LASTEXITCODE -ne 0) { throw '数据集下载未完成，请检查上方提示。' }
        return
    }
    Write-Host '[1/4] 安装 Python 和前端依赖，构建前端。'
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        $python = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        $pythonVersion = if ($python -and $python.Source -notlike '*\WindowsApps\*') { & $python.Source -V 2>$null }
        if ($pythonVersion -match '^Python 3\.13\.') {
            & $python.Source -m venv .venv
        } elseif (Get-Command py -CommandType Application -ErrorAction SilentlyContinue) {
            py -3.13 -m venv .venv
        } else {
            throw '未找到 Python 3.13。请安装 Python 3.13 并启用 Python Launcher，或将 Python 3.13 加入 PATH。'
        }
        if ($LASTEXITCODE -ne 0) { throw '创建 Python 3.13 环境失败。请确认已安装 Python 3.13。' }
    }
    & '.\.venv\Scripts\python.exe' -m pip install -r requirements.lock
    if ($LASTEXITCODE -ne 0) { throw 'Python 依赖安装失败。' }
    & '.\.venv\Scripts\python.exe' -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw '安装 PyTorch CUDA 依赖失败。' }
    & '.\.venv\Scripts\python.exe' -m pip install -e '.[multimodal,multimodal-quantization]' pyarrow
    if ($LASTEXITCODE -ne 0) { throw '安装多模态依赖失败。' }
    Push-Location -LiteralPath 'frontend'
    try {
        npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败。' }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败。' }
    } finally { Pop-Location }
    Write-Host '[2/4] 下载、校验并解压模型及推理运行库。'
    & '.\.venv\Scripts\python.exe' -m scripts.install_models
    if ($LASTEXITCODE -ne 0) { throw '模型安装失败。请检查上方提示后重新执行 setup.ps1。' }
    & '.\.venv\Scripts\python.exe' -m scripts.verify_qwen_vl_nf4 --model-dir '.\models\Qwen3-VL-Reranker-2B-nf4-workbench' --refresh-timestamps
    if ($LASTEXITCODE -ne 0) { throw '本地图文重排权重校验失败。' }
    Write-Host '[3/4] 下载训练集，保留 ZIP 分卷。'
    & '.\.venv\Scripts\python.exe' -m scripts.download_datasets training
    if ($LASTEXITCODE -ne 0) { throw '训练集下载未完成，请重新运行 setup.ps1。' }
    Write-Host '[4/4] 下载评测集，保留原始文件。'
    & '.\.venv\Scripts\python.exe' -m scripts.download_datasets evaluation
    if ($LASTEXITCODE -ne 0) { throw '评测集下载未完成，请重新运行 setup.ps1。' }
    Write-Host '安装完成。双击 启动科研工作台.cmd 启动。'
} finally { Pop-Location }
