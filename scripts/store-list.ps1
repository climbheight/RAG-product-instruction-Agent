# scripts/store-list.ps1 — 列出多向量库路由表（或查看 JSON）
param([switch]$Json)
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$argsList = @((Join-Path $PSScriptRoot 'store_cli.py'), 'list')
if ($Json) { $argsList += '--json' }
& $Py $argsList
