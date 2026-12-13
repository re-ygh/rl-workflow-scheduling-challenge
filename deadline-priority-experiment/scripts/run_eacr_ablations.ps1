param(
    [string]$Config = "config/eacr-frozen.json",
    [string]$Output = "local-runs/eacr/official",
    [int]$Workers = 4
)

$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot)
try {
    $Prestage = "$Output/ablation-prestage.pid"
    if (Test-Path -LiteralPath $Prestage) {
        $Independent = foreach ($File in Get-ChildItem -LiteralPath 'data' -Filter '*.json') {
            if ($File.BaseName -match '_rep[1-3]$' -or $File.BaseName -eq 'Montage_1000') {
                '--instance'
                $File.BaseName
            }
        }
        python -B -m rlsched.bench --config $Config --output $Output --subset dev --workers $Workers --match-updates --variants no_future fixed_preferences no_central no_set_attention no_bc untrained @Independent
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
    while (Test-Path -LiteralPath $Prestage) {
        $Owner = Get-Content -LiteralPath $Prestage -Raw -ErrorAction SilentlyContinue
        if (-not $Owner) { break }
        $Active = Get-Process -Id ([int]$Owner) -ErrorAction SilentlyContinue
        if (-not $Active) { break }
        Start-Sleep -Seconds 30
    }
    python -B -m rlsched.bench --config $Config --output $Output --subset dev --workers $Workers --match-updates --variants no_future fixed_preferences no_central no_set_attention no_bc untrained
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.feasibility
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    python -B -m analysis.stats $Output
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
