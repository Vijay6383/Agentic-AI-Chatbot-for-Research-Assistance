# Dot-source this file: . .\scripts\env.ps1
# It keeps packages and Python 3.12 inside this project, away from other projects.
$root = Split-Path -Parent $PSScriptRoot
$env:UV_PROJECT_ENVIRONMENT = 'venv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.local\python'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_PYTHON_INSTALL_BIN = '0'
$uvDir = Join-Path $root '.local\uv'
if ((Test-Path $uvDir) -and (($env:PATH -split ';') -notcontains $uvDir)) {
    $env:PATH = "$uvDir;$env:PATH"
}
