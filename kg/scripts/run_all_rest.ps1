# 补齐四本指南：先 LightRAG（统一配置），再 GraphRAG（剩余四份文档）
# 注意：脚本内不写任何中文路径字面量，全部从 $PSScriptRoot 推导，
# 否则 Windows PowerShell 5.1 会按 ANSI 解析 UTF-8 脚本、把路径弄坏。
$ErrorActionPreference = "Continue"

$WORK = $PSScriptRoot
$ROOT = Split-Path $WORK -Parent
$GUIDE = Join-Path $ROOT "VDH\parsed_guidelines"
$LOG = Join-Path $WORK "run_all_rest.log"

function Log($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -Append $LOG -Encoding utf8
}

Set-Location $WORK
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$PY = Join-Path $WORK ".venv\Scripts\python.exe"
$PYGR = Join-Path $WORK ".venv-graphrag\Scripts\python.exe"
$PYBASE = "C:\Users\Administrator\AppData\Local\Programs\Python\Python313\python.exe"

Log "=== job start ==="
Log "guide dir exists: $(Test-Path $GUIDE)"

# ---------- 1) LightRAG ----------
$env:local_api_base = "https://integrate.api.nvidia.com/v1"
$env:local_api_key = (Get-Content (Join-Path $ROOT "Nvidia apiKey.txt") -Raw).Trim()
$env:local_api_model = "nvidia/nemotron-3.5-lightning-30b-a3b"
$env:reasoning_effort = "none"
$env:LR_BASE = "https://integrate.api.nvidia.com/v1"
$env:LR_KEY = $env:local_api_key
$env:LR_CHAT = "nvidia/nemotron-3.5-lightning-30b-a3b"
$env:LR_EMBED = "nvidia/nemotron-3.5-embed-8b"
$env:LR_EMBED_DIM = "4096"
$env:LR_INPUT_TYPE = "1"
$env:LR_REASONING = "1"

$docs = @(
    @{ folder = "Hypertension"; out = "kg2_htn"; pattern = "*.md" },
    @{ folder = "Atrial_Fibrillation"; out = "kg2_af"; pattern = "*.md" },
    @{ folder = "Heart_Failure"; out = "kg2_hf"; pattern = "*.md" },
    @{ folder = "Coronary_Artery_Disease"; out = "kg2_cad1"; pattern = "*Chronic*" },
    @{ folder = "Coronary_Artery_Disease"; out = "kg2_cad2"; pattern = "*Acute*" }
)

foreach ($d in $docs) {
    $dir = Join-Path $GUIDE $d.folder
    $md = Get-ChildItem $dir -Filter *.md | Where-Object { $_.Name -like $d.pattern } | Select-Object -First 1
    if (-not $md) { Log "LightRAG SKIP $($d.out) (no input under $dir)"; continue }
    Log "LightRAG start $($d.out) <- $($md.Name)"
    if (Test-Path $d.out) { Remove-Item -Recurse -Force $d.out }
    & $PY -X utf8 lightrag_build.py $md.FullName --out $d.out --concurrency 6 --guidance-file clinical_entity_guidance.txt *> "lr_$($d.out).log"
    Log "LightRAG done  $($d.out) (exit=$LASTEXITCODE)"
}

# ---------- 2) SiliconFlow proxy ----------
$env:SF_KEY = (Get-Content (Join-Path $ROOT "SiliconFlow apiKey.txt") -Raw).Trim()
$proxy = Start-Process -FilePath $PYBASE -ArgumentList "-X", "utf8", "sf_proxy.py", "--port", "8901", "--min-interval", "3.2" -WorkingDirectory $WORK -WindowStyle Hidden -PassThru
Log "proxy pid $($proxy.Id) on 8901"
Start-Sleep -Seconds 5

# ---------- 3) GraphRAG ----------
$env:GRAPHRAG_API_KEY = "dummy-proxy-key"
$grDocs = @(
    @{ folder = "Atrial_Fibrillation"; proj = "graphrag_af"; pattern = "*.md" },
    @{ folder = "Heart_Failure"; proj = "graphrag_hf"; pattern = "*.md" },
    @{ folder = "Coronary_Artery_Disease"; proj = "graphrag_cad1"; pattern = "*Chronic*" },
    @{ folder = "Coronary_Artery_Disease"; proj = "graphrag_cad2"; pattern = "*Acute*" }
)

foreach ($d in $grDocs) {
    $dir = Join-Path $GUIDE $d.folder
    $md = Get-ChildItem $dir -Filter *.md | Where-Object { $_.Name -like $d.pattern } | Select-Object -First 1
    if (-not $md) { Log "GraphRAG SKIP $($d.proj) (no input)"; continue }

    if (-not (Test-Path $d.proj)) {
        New-Item -ItemType Directory -Force -Path $d.proj, (Join-Path $d.proj "input"), (Join-Path $d.proj "prompts") | Out-Null
        Copy-Item "graphrag_htn\settings.yaml" (Join-Path $d.proj "settings.yaml") -Force
        Copy-Item "graphrag_htn\prompts\*" (Join-Path $d.proj "prompts") -Force
        "GRAPHRAG_API_KEY=dummy-proxy-key" | Set-Content (Join-Path $d.proj ".env") -Encoding utf8
    }
    Copy-Item $md.FullName (Join-Path $d.proj "input\$($d.proj).txt") -Force
    Log "GraphRAG start $($d.proj) <- $($md.Name)"
    & $PYGR -m graphrag index --root ".\$($d.proj)" -v *> "gr_$($d.proj).log"
    if (Test-Path (Join-Path $d.proj "output\entities.parquet")) {
        Log "GraphRAG OK    $($d.proj)"
    } else {
        Log "GraphRAG FAIL  $($d.proj)"
    }
}

Log "=== job finished ==="
