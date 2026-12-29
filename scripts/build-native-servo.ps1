param(
    [Parameter(Mandatory = $true)][string]$Zig,
    [string]$Python = '.venv\Scripts\python.exe',
    [switch]$Test
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$Python = (Resolve-Path -LiteralPath $Python).Path
$paths = & $Python -c 'import pathlib, pybind11, sys; base=pathlib.Path(sys.base_prefix); print(pybind11.get_include()); print(base / "Include"); print(base / "libs" / "python312.lib")'
if ($LASTEXITCODE -ne 0 -or $paths.Count -ne 3) { throw 'Python 3.12 and pybind11 are required' }
$out = Join-Path $root 'runtime\native_servo'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$argsForBuild = @('c++', '-std=c++17', '-O2', '-shared', '-target', 'x86_64-windows-gnu',
    "-I$($paths[0])", "-I$($paths[1])", 'motion/native_servo/servo.cpp', 'motion/native_servo/bindings.cpp',
    $paths[2], '-lkernel32', '-o', (Join-Path $out '_nero_native_servo.pyd'))
& $Zig @argsForBuild
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Test) {
    & $Python -m unittest tests.test_native_servo tests.test_native_servo_owner
    exit $LASTEXITCODE
}
