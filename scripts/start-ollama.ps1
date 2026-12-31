# 课设 RAG 专用 ollama 服务启动脚本。
# 作用：把模型库固定到 E 盘独立目录，绕开 ollama 托盘旧进程不继承 OLLAMA_MODELS、
# 以及 C 盘 junction 旧库 manifest 损坏的问题。API 只通过 http://127.0.0.1:11434 调用。
# 用法：在项目根目录执行  powershell -File scripts\start-ollama.ps1

$ErrorActionPreference = 'Stop'

$ModelsRoot = 'E:\ollama\serve-models'
$OllamaExe  = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
$VarDir     = Join-Path $PSScriptRoot '..\var'

New-Item -ItemType Directory -Force $ModelsRoot | Out-Null
New-Item -ItemType Directory -Force $VarDir | Out-Null

function Test-Ollama {
    try { Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}

if (-not (Test-Ollama)) {
    Write-Host "启动 ollama serve，模型库: $ModelsRoot"
    $env:OLLAMA_MODELS = $ModelsRoot
    Start-Process -FilePath $OllamaExe -ArgumentList 'serve' -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $VarDir 'ollama.out.log') `
        -RedirectStandardError  (Join-Path $VarDir 'ollama.err.log')
}

for ($i = 0; $i -lt 30; $i++) {
    if (Test-Ollama) { break }
    Start-Sleep -Seconds 1
}

if (-not (Test-Ollama)) {
    Write-Error "ollama 30s 内未就绪，见 var/ollama.err.log"
    exit 1
}

# 端口可能是托盘 ollama 占用（旧模型库）。确认课设模型在当前服务里可见。
$tags = (Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 5).models.name
Write-Host "ollama 已就绪，当前模型: $($tags -join ', ')"
if ($tags -notcontains 'qwen3-4b-rag:latest') {
    Write-Warning "当前 11434 服务里没有 qwen3-4b-rag。若上面是托盘自启的旧库，请完全退出 ollama 托盘后重跑本脚本。"
}
