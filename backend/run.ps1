$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$environmentPath = Join-Path $repositoryRoot ".venv-backend"
$pythonPath = Join-Path $environmentPath "Scripts\python.exe"
$requirementsPath = Join-Path $repositoryRoot "requirements.txt"

if (-not (Test-Path $pythonPath)) {
    $pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
    $basePython = $null

    if ($null -ne $pythonLauncher) {
        $pythonRuntimes = & $pythonLauncher.Source -0p 2>$null
        foreach ($runtime in $pythonRuntimes) {
            if ($runtime -match '^\s*-\S+\s+\*?\s*(?<path>[A-Za-z]:\\.*\\python\.exe)\s*$') {
                $candidate = $matches["path"]
                $version = & $candidate -c "import sys; print('%s.%s' % sys.version_info[:2])" 2>$null
                if ($LASTEXITCODE -eq 0 -and $version -eq "3.11") {
                    $basePython = $candidate
                    break
                }
            }
        }
    }

    if ($null -eq $basePython) {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -ne $pythonCommand) {
            $version = & $pythonCommand.Source -c "import sys; print('%s.%s' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and $version -eq "3.11") {
                $basePython = $pythonCommand.Source
            }
        }
    }

    if ($null -eq $basePython) {
        throw "Python 3.11 is required. Install it, then retry."
    }

    & $basePython -m venv $environmentPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the backend Python 3.11 environment."
    }
}

$dependencyCheck = "import importlib.util, sys; modules = ('cv2', 'fastapi', 'numpy', 'PIL', 'sklearn', 'skimage', 'torch', 'torchvision', 'uvicorn'); sys.exit(0 if all(importlib.util.find_spec(module) for module in modules) else 1)"
& $pythonPath -c $dependencyCheck
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing backend dependencies from requirements.txt..."
    & $pythonPath -m pip install -r $requirementsPath
    if ($LASTEXITCODE -ne 0) {
        throw "Backend dependency installation failed."
    }

}

$requiredImports = "import cv2, fastapi, numpy, PIL, sklearn, skimage, torch, torchvision, uvicorn"
& $pythonPath -c $requiredImports
if ($LASTEXITCODE -ne 0) {
    throw "One or more backend dependencies could not be imported."
}

Push-Location $repositoryRoot
try {
    & $pythonPath -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    if ($LASTEXITCODE -ne 0) {
        throw "The backend server exited with an error."
    }
}
finally {
    Pop-Location
}
