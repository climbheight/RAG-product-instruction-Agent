# 对比两个向量库（只读，不修改库）
# 用法: .\scripts\compare-stores.ps1 [-StoreA <库ID>] [-StoreB <库ID>] [-OcrRefStore <库ID>] [-Out docs\compare.json]
# 不传 -StoreA/-StoreB 时由 compare_stores.py 从注册表/环境变量解析（A 默认 LEGACY 基线库，B 默认注册表另一已建库）。
param(
    [string]$StoreA = "",
    [string]$StoreB = "",
    [string]$OcrRefStore = "",
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$argsList = @("scripts\compare_stores.py")
if ($StoreA) { $argsList += @("--store-a", $StoreA) }
if ($StoreB) { $argsList += @("--store-b", $StoreB) }
if ($OcrRefStore) { $argsList += @("--ocr-ref-store", $OcrRefStore) }
if ($Out) { $argsList += @("--out", $Out) }
& $Py @argsList
exit $LASTEXITCODE
