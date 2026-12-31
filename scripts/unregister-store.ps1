# scripts/unregister-store.ps1 — 从路由注册表注销指定向量库（默认绝不删除磁盘文件；v1-legacy 受保护不可注销）
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\unregister-store.ps1 my-old-store
#   如确需连同该库持久化目录一起删除（仅限非只读自建库，禁止 vectorstore/ 等保护目录），显式加 -DeleteFiles
param(
    [Parameter(Mandatory=$true, Position=0)][string]$StoreId,
    [switch]$DeleteFiles
)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$argsList = @((Join-Path $PSScriptRoot 'store_cli.py'), 'unregister', $StoreId)
if ($DeleteFiles) { $argsList += '--delete-files' }
& $Py $argsList
if ($LASTEXITCODE -ne 0) { throw "注销向量库失败（退出码 $LASTEXITCODE）" }
