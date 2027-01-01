param(
    [ValidateRange(1,65535)][int]$Port = 8765,
    [ValidateRange(1,65535)][int]$AnswerPort = 8894,
    [ValidateRange(1,65535)][int]$EmbeddingPort = 8910,
    [ValidateRange(4096,32768)][int]$Context = 32768,
    [ValidateSet('cpu','cuda','auto')][string]$RetrievalDevice = 'cpu',
    [ValidateSet('consistency','standard','consistent')][string]$Checkpoint = 'consistency',
    [switch]$Cpu
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$assets = Join-Path $root 'models\local-vlm-generator'
$weights = Join-Path $root 'models\finetuned-answer'
# 兼容旧启动参数和发布包中的模型文件名。
if ($Checkpoint -eq 'consistent') { $Checkpoint = 'consistency' }
$filename = if ($Checkpoint -eq 'consistency') { 'consistent.gguf' } else { 'standard.gguf' }
$model = Join-Path $weights $filename
$vision = Join-Path $weights 'mmproj-BF16.gguf'
$alias = if ($Checkpoint -eq 'consistency') { '一致性微调' } else { '普通微调' }
$manifest = @{
    default_backend = 'cuda'
    max_image_tokens = 1024
    prompt_profile = 'qwen2b'
    image_position = 'first'
}
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "缺少$($alias)生成权重：$model。请按使用说明准备所选模型。"
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw '完整启动需要支持 CUDA 的 NVIDIA 显卡及驱动。'
}
$memory = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1
$limitedGpu = $memory -match '^\d+$' -and [int]$memory -lt 6144
if ($limitedGpu -and [int]$memory -ge 5000 -and -not $PSBoundParameters.ContainsKey('RetrievalDevice')) {
    $RetrievalDevice = 'cuda'
}
$sharedGpu = $limitedGpu -and -not $Cpu -and [int]$memory -ge 5000
$flavor = if ($Cpu -or ($limitedGpu -and -not $sharedGpu)) { 'cpu' } else { $manifest.default_backend }
if ($flavor -eq 'cpu' -or $sharedGpu) {
    # 控制逐页编码和复核的耗时，原始 PDF 保持不变。
    $manifest.max_image_tokens = 384
}
$runtime = Join-Path $assets "runtime\$flavor\llama-server.exe"
foreach ($file in @($runtime, $model, $vision)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "缺少本地部署文件 $file" }
}
$python = Join-Path $root '.venv\Scripts\python.exe'
$embeddingDir = Join-Path $root 'models\multilingual-minilm-e8f8c211'
$colsmolAdapter = Join-Path $root 'models\colsmol-500m-local-0aaa9726'
$colsmolBase = Join-Path $root 'models\colsmol-base-650243e9'
$reranker = Join-Path $root 'models\Qwen3-VL-Reranker-2B-nf4-workbench'
foreach ($file in @($python,
    (Join-Path $embeddingDir 'model.safetensors'),
    (Join-Path $colsmolAdapter 'adapter_model.safetensors'),
    (Join-Path $colsmolBase 'model.safetensors'),
    (Join-Path $reranker '.research-agent-quantized.json'),
    (Join-Path $root 'frontend\dist\index.html'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "缺少启动文件 $file，请按使用说明完成安装。" }
}
$ports = @($Port, $AnswerPort, $EmbeddingPort)
if (($ports | Select-Object -Unique).Count -ne $ports.Count) { throw '工作台与各模型服务需要使用不同端口。' }
foreach ($listenPort in $ports) {
    if (Get-NetTCPConnection -LocalPort $listenPort -State Listen -ErrorAction SilentlyContinue) {
        throw "端口 $listenPort 已被占用，请指定其他端口。"
    }
}

$dataRoot = if (-not $env:RESEARCH_DATA_DIR) { Join-Path $root 'data' }
    elseif ([IO.Path]::IsPathRooted($env:RESEARCH_DATA_DIR)) { $env:RESEARCH_DATA_DIR }
    else { Join-Path $root $env:RESEARCH_DATA_DIR }
$logs = Join-Path $dataRoot 'local-answer-logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$id = [Guid]::NewGuid().ToString('N')
$stdout = Join-Path $logs "$id.stdout.log"
$stderr = Join-Path $logs "$id.stderr.log"
$oldBase = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_BASE_URL', 'Process')
$oldName = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_MODEL_NAME', 'Process')
$oldProfile = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_PROFILE', 'Process')
$oldImagePosition = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_IMAGE_POSITION', 'Process')
$runtimeVariables = @{
    RESEARCH_MULTIMODAL_RERANKER_PATH = $reranker
    RESEARCH_MULTIMODAL_RERANKER_DEVICE = 'cuda'
    RESEARCH_MULTIMODAL_RERANKER_QUANTIZATION = 'none'
    RESEARCH_MULTIMODAL_RERANKER_CANDIDATES = '6'
    RESEARCH_MULTIMODAL_RERANKER_URL = ''
    RESEARCH_COLSMOL_ADAPTER_DIR = $colsmolAdapter
    RESEARCH_COLSMOL_BASE_DIR = $colsmolBase
    RESEARCH_VISUAL_DEVICE = $RetrievalDevice
    RESEARCH_LOCAL_ANSWER_SHARE_GPU = if ($sharedGpu) { 'true' } else { 'false' }
}
$oldRuntimeVariables = @{}
if ($limitedGpu -and -not $PSBoundParameters.ContainsKey('Context')) {
    $Context = if ($flavor -eq 'cpu') { 8192 } else { 12288 }
}
$layers = if ($flavor -eq 'cpu') { '0' } else { '99' }
$arguments = @(
    '--model', ('"' + $model + '"'), '--mmproj', ('"' + $vision + '"'),
    '--host', '127.0.0.1', '--port', "$AnswerPort", '--alias', $alias,
    '--ctx-size', "$Context", '--parallel', '1', '--n-gpu-layers', $layers,
    '--image-max-tokens', "$($manifest.max_image_tokens)", '--cache-ram', '0'
)
$arguments += @('--image-min-tokens', "$($manifest.max_image_tokens)")
if ($sharedGpu) {
    $arguments += @('--sleep-idle-seconds','2','--flash-attn','on','--cache-type-k','q8_0','--cache-type-v','q8_0','--no-mmproj-offload','--threads','6','--threads-batch','6')
}
if ($flavor -eq 'cpu') {
    $arguments += @('--no-mmproj-offload', '--threads', '6', '--threads-batch', '6', '--ubatch-size', '128')
} elseif ($flavor -eq 'vulkan') {
    $discrete = & $runtime --list-devices | Select-String '^\s*(Vulkan\d+):\s*NVIDIA' | Select-Object -First 1
    if ($discrete) { $arguments += @('--device', $discrete.Matches[0].Groups[1].Value) }
} elseif ($flavor -eq 'cuda') {
    $cudaDevice = & $runtime --list-devices | Select-String '^\s*(CUDA\d+):' | Select-Object -First 1
    if (-not $cudaDevice) { throw '本机未检测到 CUDA 设备，可用 -Cpu 启动。' }
    $arguments += @('--device', $cudaDevice.Matches[0].Groups[1].Value)
}
$server = $null
try {
    $launchArgs = @{
        FilePath = $runtime
        ArgumentList = $arguments
        WorkingDirectory = $root
        WindowStyle = 'Hidden'
        RedirectStandardOutput = $stdout
        RedirectStandardError = $stderr
        PassThru = $true
    }
    $server = Start-Process @launchArgs
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline) {
        $server.Refresh()
        if ($server.HasExited) { throw "本地回答模型未能启动，详见 $stderr" }
        try {
            $models = Invoke-RestMethod -Uri "http://127.0.0.1:$AnswerPort/v1/models" -TimeoutSec 2
            $ready = @($models.data.id) -contains $alias
        } catch { $ready = $false }
        if ($ready) {
            $listener = @(Get-NetTCPConnection -LocalPort $AnswerPort -State Listen |
                Where-Object { $_.LocalAddress -eq '127.0.0.1' })
            if ($listener.Count -ne 1 -or $listener[0].OwningProcess -ne $server.Id) {
                throw '回答端口由另一进程持有，请更换端口。'
            }
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { throw "本地回答模型在 120 秒内未就绪，详见 $stderr" }
    $env:RESEARCH_LOCAL_ANSWER_BASE_URL = "http://127.0.0.1:$AnswerPort/v1"
    $env:RESEARCH_LOCAL_ANSWER_MODEL_NAME = $alias
    $env:RESEARCH_LOCAL_ANSWER_PROFILE = $manifest.prompt_profile
    $env:RESEARCH_LOCAL_ANSWER_IMAGE_POSITION = $manifest.image_position
    foreach ($key in $runtimeVariables.Keys) {
        $oldRuntimeVariables[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $runtimeVariables[$key], 'Process')
    }
    Write-Host "本地回答模型 $alias 已就绪（$flavor），工作台地址为 http://127.0.0.1:$Port"
    Push-Location -LiteralPath $root
    try {
        & $python -m research_agent.cli --port $Port --local-embedding-dir $embeddingDir --embedding-port $EmbeddingPort
        if ($LASTEXITCODE -ne 0) { throw '工作台启动失败。' }
    } finally {
        Pop-Location
    }
} finally {
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_BASE_URL', $oldBase, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_MODEL_NAME', $oldName, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_PROFILE', $oldProfile, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_IMAGE_POSITION', $oldImagePosition, 'Process')
    foreach ($key in $oldRuntimeVariables.Keys) {
        [Environment]::SetEnvironmentVariable($key, $oldRuntimeVariables[$key], 'Process')
    }
    if ($server) {
        $server.Refresh()
        if (-not $server.HasExited) {
            $server.Kill()
            $server.WaitForExit()
        }
    }
}
