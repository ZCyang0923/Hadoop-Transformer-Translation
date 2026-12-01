param(
    [Parameter(Mandatory = $true)][string]$SshHost,
    [Parameter(Mandatory = $true)][string]$HdfsInput,
    [Parameter(Mandatory = $true)][string]$HdfsOutput,
    [string]$CondaExe = "F:\anaconda\Scripts\conda.exe",
    [string]$Environment = "opus_mt",
    [int]$BatchSize = 16
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if ($SshHost -notmatch '^[A-Za-z0-9._-]+$') { throw "Use an SSH config alias, for example hadoop103." }
foreach ($remotePath in @($HdfsInput, $HdfsOutput)) {
    if ($remotePath -notmatch '^hdfs://[A-Za-z0-9._:/-]+$') {
        throw "Expected an HDFS URI containing only letters, digits, '.', '_', '/', ':' and '-': $remotePath"
    }
}
if (-not (Test-Path -LiteralPath $CondaExe)) { throw "Conda executable not found: $CondaExe" }

$RunId = [Guid]::NewGuid().ToString('N')
$RemoteStage = "/tmp/opus_mt_$RunId"
$LocalStage = Join-Path $ProjectRoot "work\hdfs_translate_$RunId"
New-Item -ItemType Directory -Path $LocalStage -Force | Out-Null
$RemoteInput = "$RemoteStage/input.jsonl"
$RemoteOutput = "$RemoteStage/output.jsonl"
$LocalInput = Join-Path $LocalStage "input.jsonl"
$LocalOutput = Join-Path $LocalStage "output.jsonl"
$LocalStats = "$LocalOutput.stats.json"
$RemoteStats = "$RemoteOutput.stats.json"
$HdfsStatsOutput = "$HdfsOutput.stats.json"

Write-Host "Fetching HDFS input to the local machine for OPUS-MT inference..."
ssh $SshHost "set -e; mkdir -p '$RemoteStage'; hdfs dfs -get '$HdfsInput' '$RemoteInput'"
if ($LASTEXITCODE -ne 0) { throw "HDFS input fetch failed (ssh exit $LASTEXITCODE)." }
scp "${SshHost}:$RemoteInput" $LocalInput
if ($LASTEXITCODE -ne 0) { throw "Input transfer failed (scp exit $LASTEXITCODE)." }

Push-Location $ProjectRoot
try {
    & $CondaExe run -n $Environment python scripts\batch_translate.py $LocalInput `
        --output $LocalOutput --batch-size $BatchSize --device auto
    if ($LASTEXITCODE -ne 0) { throw "Local OPUS-MT batch inference failed (exit $LASTEXITCODE)." }
}
finally {
    Pop-Location
}

Write-Host "Transferring translations back to HDFS without overwriting existing files..."
scp $LocalOutput "${SshHost}:$RemoteOutput"
if ($LASTEXITCODE -ne 0) { throw "Result transfer failed (scp exit $LASTEXITCODE)." }
scp $LocalStats "${SshHost}:$RemoteStats"
if ($LASTEXITCODE -ne 0) { throw "Statistics transfer failed (scp exit $LASTEXITCODE)." }
ssh $SshHost "set -e; if hdfs dfs -test -e '$HdfsOutput' || hdfs dfs -test -e '$HdfsStatsOutput'; then echo 'Refusing to overwrite an existing HDFS path.' >&2; exit 4; fi; hdfs dfs -put '$RemoteOutput' '$HdfsOutput'; hdfs dfs -put '$RemoteStats' '$HdfsStatsOutput'; hdfs dfs -ls '$HdfsOutput' '$HdfsStatsOutput'"
if ($LASTEXITCODE -ne 0) { throw "HDFS result upload/verification failed (ssh exit $LASTEXITCODE)." }

Write-Host "Local translation output: $LocalOutput"
Write-Host "Remote staging files remain at $RemoteStage on $SshHost; HDFS output: $HdfsOutput"
