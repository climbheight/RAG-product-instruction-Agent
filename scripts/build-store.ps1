# scripts/build-store.ps1 — 一键重建 16 份手册的新向量库（自动注册路由，绝不覆盖 v1 vectorstore/）
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 v2-section
#   powershell -ExecutionPolicy Bypass -File scripts\build-store.ps1 v3-compact -ReuseElements vectorstores\v2_section\extracted -ChunkMax 340 -ChunkMin 200 -Overlap 50
param(
    [Parameter(Position=0)][string]$StoreId = $env:RAG_BUILD_STORE_ID,
    [switch]$Reparse,
    [string]$ReuseElements = '',
    [Nullable[int]]$ChunkMin = $null,
    [Nullable[int]]$ChunkMax = $null,
    [Nullable[int]]$Overlap = $null,
    [string]$Label = '',
    [switch]$SetDefault,
    [int]$LimitDocs = 0,
    [int]$ParentMax = 1100,
    [int]$H2FlushThreshold = 140
)
if (-not $StoreId) { throw "必须指定 StoreId（位置参数 0）或设置环境变量 RAG_BUILD_STORE_ID；脚本不再写死默认库名。" }
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$argsList = @((Join-Path $PSScriptRoot 'store_cli.py'), 'build', $StoreId)
if ($Reparse) { $argsList += '--reparse' }
if ($ReuseElements) { $argsList += @('--reuse-elements', $ReuseElements) }
if ($null -ne $ChunkMin) { $argsList += @('--chunk-min', "$ChunkMin") }
if ($null -ne $ChunkMax) { $argsList += @('--chunk-max', "$ChunkMax") }
if ($null -ne $Overlap) { $argsList += @('--overlap', "$Overlap") }
if ($Label) { $argsList += @('--label', $Label) }
if ($SetDefault) { $argsList += '--set-default' }
if ($LimitDocs -gt 0) { $argsList += @('--limit-docs', "$LimitDocs") }
$argsList += @('--parent-max', "$ParentMax")
$argsList += @('--h2-flush-threshold', "$H2FlushThreshold")
& $Py $argsList
if ($LASTEXITCODE -ne 0) { throw "建库失败（退出码 $LASTEXITCODE）" }
