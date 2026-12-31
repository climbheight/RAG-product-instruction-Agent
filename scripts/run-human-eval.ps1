# scripts/run-human-eval.ps1 — 一键跑人味评测集（64 正例 + 14 负例，可指定任意已建库）
# 用法:
#   .\scripts\run-human-eval.ps1                        # 测当前路由激活库（真实 Ollama 生成）
#   .\scripts\run-human-eval.ps1 -StoreIds v1-legacy,v2-section
#   .\scripts\run-human-eval.ps1 -AllBuilt -NoLlm        # 只测检索与门控（秒级）
param(
    [string[]]$StoreIds = @(),
    [switch]$AllBuilt,
    [switch]$NoLlm,
    [int]$Limit = 0,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$argsList = @((Join-Path $PSScriptRoot "run_human_eval.py"))
if ($AllBuilt) { $argsList += "--all-built" }
foreach ($s in $StoreIds) { $argsList += @("--store-id", $s) }
if ($NoLlm) { $argsList += "--no-llm" }
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }
if ($Out) { $argsList += @("--out", $Out) }
& $Py @argsList
exit $LASTEXITCODE