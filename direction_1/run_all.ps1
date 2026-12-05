# The whole go/no-go test on the synthetic site: scenes, splats, analysis (~20 min).
# From the repo folder:
#   powershell -ExecutionPolicy Bypass -File direction_1\run_all.ps1
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$impl = Join-Path (Split-Path $here -Parent) "3dgs-implementation"
$py = Join-Path $impl ".venv\Scripts\python.exe"

& $py "$here\make_scenes.py"
if ($LASTEXITCODE -ne 0) { throw "make_scenes failed" }

# level, scene folder, training steps. walk_short is the walk scene trained for
# fewer steps: the same photos, a less finished splat.
$runs = @(
    @("orbit", "orbit", 7000),
    @("walk", "walk", 7000),
    @("walk_sparse", "walk_sparse", 7000),
    @("walk_noisy", "walk_noisy", 7000),
    @("walk_short", "walk", 1500),
    @("walk_sfm", "walk_sfm", 7000),
    @("walk_random", "walk_random", 7000)
)
foreach ($r in $runs) {
    & $py "$impl\scripts\03_train.py" --backend gsplat --scene "$here\data\$($r[1])" --iters $r[2] `
        --max-gaussians 1000000 --out "$here\outputs\$($r[0])\splat"
    if ($LASTEXITCODE -ne 0) { throw "training $($r[0]) failed" }
}

& $py "$here\test_method.py"
