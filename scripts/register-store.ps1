# scripts/register-store.ps1 — 把任意已建好的向量库目录注册进路由（以后建第 N 个库直接索引过来即可）
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\register-store.ps1 my-v3 E:\code\软件课设智能体\vectorstores\my_v3
param(
    [Parameter(Mandatory=$true, Position=0)][string]$StoreId,
    [Parameter(Mandatory=$true, Position=1)][string]$PersistDir,
    [string]$SourceRoot = '',
    [string]$Label = '',
    [switch]$ReadOnly,
    [switch]$SetDefault
)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$argsList = @((Join-Path $PSScriptRoot 'store_cli.py'), 'register', $StoreId, $PersistDir)
if ($SourceRoot) { $argsList += @('--source-root', $SourceRoot) }
if ($Label) { $argsList += @('--label', $Label) }
if ($ReadOnly) { $argsList += '--readonly' }
if ($SetDefault) { $argsList += '--set-default' }
& $Py $argsList
if ($LASTEXITCODE -ne 0) { throw "注册向量库失败（退出码 $LASTEXITCODE）" }
