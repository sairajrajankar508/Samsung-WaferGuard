# Windows stand-in for make:  .\make.ps1 data | features | train | ... | all | test | lint
param([Parameter(Position = 0)][string]$Target = "all")
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $PSScriptRoot
function Invoke-Step([string[]]$Arguments) {
    & $py @Arguments
    if ($LASTEXITCODE -ne 0) { throw "step failed: $Arguments" }
}
switch ($Target) {
    "test" { Invoke-Step @("-m", "pytest", "--cov=waferguard", "--cov-report=term-missing") }
    "lint" {
        Invoke-Step @("-m", "ruff", "check", ".")
        Invoke-Step @("-m", "ruff", "format", "--check", "waferguard", "tests")
        Invoke-Step @("-m", "mypy", "waferguard")
    }
    "all" { foreach ($s in "data", "features", "train", "index", "eval", "serve") { Invoke-Step @("-m", "waferguard.cli", $s) } }
    default { Invoke-Step @("-m", "waferguard.cli", $Target) }
}
