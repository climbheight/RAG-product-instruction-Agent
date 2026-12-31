# 课设后端一键启动：先确保 E 盘 ollama 服务，再前台跑 FastAPI（Ctrl+C 停止）。
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1 -StoreId v2-section   # 指定本次进程启动使用的库（不改注册表默认）
#   powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1 -Port 8001
param(
    [string]$StoreId = '',
    [int]$Port = 8000
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

& (Join-Path $PSScriptRoot 'start-ollama.ps1')

Set-Location $Root
if ($StoreId) {
    # 通过环境变量 VECTOR_STORE 指定本进程向量库（优先级高于注册表 default，不修改注册表）
    $env:VECTOR_STORE = $StoreId
    Write-Host "本次启动指定向量库 VECTOR_STORE=$StoreId"
} else {
    Remove-Item Env:\VECTOR_STORE -ErrorAction SilentlyContinue
    Write-Host "使用 configs/vectorstores.json 中的默认向量库（default）"
}
Write-Host "启动 FastAPI: http://127.0.0.1:$Port （前端已构建在 web/dist）"
& (Join-Path $Root '.venv\Scripts\python.exe') -m uvicorn api.server:app --host 127.0.0.1 --port $Port
