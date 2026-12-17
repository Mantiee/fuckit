param(
    [string]$Source = ".\crafter_ppo_runs\baseline_v027",
    [int]$Seed = 2701,
    [int]$Updates = 8,
    [string]$Prefix = ".\crafter_ppo_runs\optbench_v027"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runner = Join-Path $ScriptDir "crafter_ppo_resnet_optimized.py"

if (-not (Test-Path $Runner)) { throw "Missing $Runner" }
if (-not (Test-Path (Join-Path $Source "report.json"))) { throw "Missing source report: $Source" }
if (-not (Test-Path (Join-Path $Source "seed$Seed.pt"))) { throw "Missing source checkpoint for seed $Seed" }

$Modes = @("baseline", "fast", "graph", "overlap")
$Reports = @()

foreach ($Mode in $Modes) {
    $Out = $Prefix + "_" + $Mode
    if (Test-Path $Out) {
        throw "Output already exists: $Out. Change -Prefix; source run is never overwritten."
    }

    Write-Host ""
    Write-Host "=== $Mode : $Updates updates from the same immutable checkpoint ===" -ForegroundColor Cyan
    & python $Runner --resume-from $Source --out $Out --seed $Seed --mode $Mode --updates $Updates --max-seconds 1800
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "$Mode failed. No source checkpoint was modified. Remaining modes were not started."
        break
    }

    $ReportPath = Join-Path $Out "report.json"
    if (-not (Test-Path $ReportPath)) { throw "Missing report: $ReportPath" }
    $Report = Get-Content $ReportPath -Raw | ConvertFrom-Json
    if ($Report.status -ne "BENCH_COMPLETE") {
        Write-Warning "$Mode ended with status $($Report.status)."
        break
    }

    $SeedReport = $Report.seeds."$Seed"
    $Parity = "n/a"
    if ($Report.inference_parity) {
        $Parity = "$([math]::Round(100 * $Report.inference_parity.action_agreement, 2))%"
    }

    $Reports += [pscustomobject]@{
        Mode = $Mode
        AllInStepsPerSecond = [math]::Round($Report.benchmark_allin_steps_per_s, 2)
        UpdateOnlyStepsPerSecond = [math]::Round($SeedReport.benchmark_profile.steps_per_s, 2)
        UpdateP50Seconds = [math]::Round($SeedReport.benchmark_profile.update_p50_s, 3)
        UpdateP95Seconds = [math]::Round($SeedReport.benchmark_profile.update_p95_s, 3)
        PeakVRAMMiB = [math]::Round($SeedReport.benchmark_profile.peak_allocated_mib, 0)
        ActionParity = $Parity
        ModelHash = $SeedReport.model_state_sha256
        TrajectoryHash = $SeedReport.trajectory_sha256
        Report = $ReportPath
    }
}

Write-Host ""
Write-Host "=== Comparison ===" -ForegroundColor Cyan
$Reports | Format-Table Mode, AllInStepsPerSecond, UpdateOnlyStepsPerSecond, UpdateP50Seconds, UpdateP95Seconds, PeakVRAMMiB, ActionParity -AutoSize
if ($Reports.Count -gt 1) {
    Write-Host ""
    Write-Host "Exact equivalence checks:"
    $Reports | Select-Object Mode, ModelHash, TrajectoryHash | Format-Table -AutoSize
}
Write-Host ""
Write-Host "Each mode started from the same source checkpoint. Original run remains unchanged."
