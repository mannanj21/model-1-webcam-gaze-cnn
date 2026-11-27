param(
    [ValidateSet('baseline', 'cnn', 'baseline-cv', 'cnn-cv', 'cnn-all')]
    [string]$Model = 'baseline',
    [string]$Output = '',
    [string]$Device = 'cpu',
    [int]$Folds = 4
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$input = Join-Path $projectRoot 'runs\prepared\cilia_session6.csv'
$config = Join-Path $projectRoot 'configs\default.yaml'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
if (-not (Test-Path -LiteralPath $input)) {
    throw "Prepared session-6 input not found. Run prepare-cilia and select-recordings first."
}
if (-not $Output) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $Output = Join-Path $projectRoot "runs\manual-$Model-session6-$stamp"
}
if (Test-Path -LiteralPath $Output) {
    throw "Refusing to overwrite existing output directory: $Output"
}

$env:PYTHONPATH = Join-Path $projectRoot 'src'
if ($Model -eq 'baseline') {
    & $python -m gaze_heatmap.cli train-baseline --input $input --output $Output --config $config
} elseif ($Model -eq 'cnn') {
    & $python -m gaze_heatmap.cli train-cnn --input $input --output $Output --config $config --device $Device
} elseif ($Model -eq 'baseline-cv') {
    & $python -m gaze_heatmap.cli evaluate-baseline-cv --input $input --output $Output --config $config --folds $Folds
} elseif ($Model -eq 'cnn-cv') {
    & $python -m gaze_heatmap.cli evaluate-cnn-cv --input $input --output $Output --config $config --folds $Folds --device $Device
} else {
    & $python -m gaze_heatmap.cli train-cnn-all --input $input --output $Output --config $config --device $Device
}

if ($LASTEXITCODE -ne 0) {
    throw "Training failed with exit code $LASTEXITCODE. No successful training artifact was produced."
}

$reviewFile = if ($Model -eq 'cnn-all') { 'training_summary.json' } else { 'metrics.json' }
Write-Host "Training completed. Review: $Output\$reviewFile"
