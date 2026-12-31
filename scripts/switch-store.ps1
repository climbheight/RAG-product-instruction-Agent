# scripts/switch-store.ps1 — 一键切换向量库（默认持久化到注册表并同步热切运行中的 FastAPI）
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v2-section
#   powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v1-legacy
#   powershell -ExecutionPolicy Bypass -File scripts\switch-store.ps1 v2-section -NoPersist   # 只热切不修改重启默认库
param(
    [Parameter(Mandatory=$true, Position=0)][string]$StoreId,
    [switch]$NoPersist,
    [switch]$NoLiveApi,
    [string]$ApiBase = 'http://127.0.0.1:8000'
)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$argsList = @((Join-Path $PSScriptRoot 'store_cli.py'), 'switch', $StoreId)
if (-not $NoPersist) { $argsList += '--persist' }
if ($NoLiveApi) { $argsList += '--no-live-api' }
$argsList += @('--api-base', $ApiBase)
& $Py $argsList
if ($LASTEXITCODE -ne 0) { throw "切换向量库失败（退出码 $LASTEXITCODE）" }
