# The counting test on the 7-pile site: scenes, splats, counts (~20 min).
# From the repo folder:
#   powershell -ExecutionPolicy Bypass -File direction_1\run_counting.ps1
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$impl = Join-Path (Split-Path $here -Parent) "3dgs-implementation"
$py = Join-Path $impl ".venv\Scripts\python.exe"

& $py "$here\counting.py" make
if ($LASTEXITCODE -ne 0) { throw "making the counting scenes failed" }

# level, scene folder, training steps (as in run_all.ps1)
$runs = @(
    @("orbit", "count_orbit", 7000),
    @("walk", "count_walk", 7000),
    @("walk_sparse", "count_walk_sparse", 7000),
    @("walk_noisy", "count_walk_noisy", 7000),
    @("walk_short", "count_walk", 1500),
    @("walk_sfm", "count_walk_sfm", 7000),
    @("walk_random", "count_walk_random", 7000)
)
foreach ($r in $runs) {
    & $py "$impl\scripts\03_train.py" --backend gsplat --scene "$here\data\$($r[1])" --iters $r[2] `
        --max-gaussians 1000000 --out "$here\outputs\counting\$($r[0])\splat"
    if ($LASTEXITCODE -ne 0) { throw "training $($r[0]) failed" }
}

& $py "$here\counting.py" score
