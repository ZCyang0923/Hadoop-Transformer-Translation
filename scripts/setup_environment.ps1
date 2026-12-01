param(
    [string]$CondaExe = "F:\anaconda\Scripts\conda.exe",
    [string]$Environment = "opus_mt"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $CondaExe)) {
    throw "Conda executable not found: $CondaExe"
}

Write-Host "Conda environments:"
& $CondaExe env list
Write-Host "Checking Python/PyTorch/CUDA in '$Environment':"
& $CondaExe run -n $Environment python -c "import sys,torch; print(sys.version); print(sys.executable); print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
if ($LASTEXITCODE -ne 0) { throw "Environment check failed for $Environment" }

Write-Host "Checking project dependencies:"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
& $CondaExe run -n $Environment python -c "import torch, pandas, numpy, sentencepiece, sacrebleu, ctranslate2, streamlit, yaml, matplotlib, sklearn, pytest; print('required modules import successfully'); print('CTranslate2:', ctranslate2.__version__, 'CUDA devices:', ctranslate2.get_cuda_device_count())"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Some packages are missing. Install with: conda run -n $Environment python -m pip install -r `"$ProjectRoot\requirements.txt`""
    exit 1
}
