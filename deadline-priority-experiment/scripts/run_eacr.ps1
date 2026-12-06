param(
    [ValidateSet("dev", "confirmatory", "all")][string]$Subset = "all",
    [string]$Config = "config/eacr-cpu.json",
    [string]$Output = "local-runs/eacr/official",
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot)
try {
    python -B -m analysis.integrity
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m rlsched.bench --config $Config --output $Output --subset $Subset --workers $Workers --variants full daqtorl mineft random
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.audit "$Output/full"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $ValidatorArgs = @()
    if ($Subset -ne "all") { $ValidatorArgs += "--allow-partial" }
    python -B -m benchmark.batch_validate --schedules "$Output/full/schedules" --output "$Output/full/validated_metrics.csv" @ValidatorArgs
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.feasibility
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.stats $Output
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
