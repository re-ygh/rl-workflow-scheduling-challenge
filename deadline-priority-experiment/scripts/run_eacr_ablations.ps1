param(
    [string]$Config = "config/eacr-cpu.json",
    [string]$Output = "local-runs/eacr/ablations",
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot)
try {
    python -B -m rlsched.bench --config $Config --output $Output --subset dev --workers $Workers --variants full no_future fixed_preferences no_central no_set_attention no_bc untrained random
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.feasibility
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.stats $Output
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
