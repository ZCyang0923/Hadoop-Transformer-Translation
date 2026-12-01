param(
    [ValidateSet("both", "en-zh", "zh-en")]
    [string]$Direction = "both",
    [string]$CondaExe = "F:\anaconda\Scripts\conda.exe",
    [string]$Environment = "nlp",
    [int]$Epochs = 20
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $CondaExe)) { throw "Conda not found: $CondaExe" }
Push-Location $ProjectRoot
try {
    $directions = if ($Direction -eq "both") { @("en-zh", "zh-en") } else { @($Direction) }
    foreach ($item in $directions) {
        Write-Host "Training direction $item"
        & $CondaExe run -n $Environment python -m src.training.train `
            --direction $item --epochs $Epochs
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $item (exit $LASTEXITCODE)" }
    }
}
finally {
    Pop-Location
}
