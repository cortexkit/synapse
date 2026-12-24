param(
    [Parameter(Mandatory)][string]$Archive,
    [switch]$RequireGpu
)
$ErrorActionPreference = 'Stop'
$root = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$savedPath = $env:PATH
New-Item -ItemType Directory $root | Out-Null
function Invoke-Worker([string]$Exe, [string]$Argument) {
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.Arguments = $Argument
    $info.WorkingDirectory = Split-Path $Exe
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($info)
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    try {
        if (!$process.WaitForExit(15000)) { $process.Kill(); throw 'Worker probe exceeded 15 seconds' }
        return @{ Code = $process.ExitCode; Out = $stdout.GetAwaiter().GetResult(); Err = $stderr.GetAwaiter().GetResult() }
    } finally { $process.Dispose() }
}
try {
    $package = Join-Path $root 'package'
    Expand-Archive $Archive $package
    $notices = Get-Item -LiteralPath (Join-Path $package 'THIRD-PARTY-NOTICES.md')
    if ($notices.PSIsContainer -or $notices.Length -eq 0) { throw 'Missing root third-party notices' }
    $exe = Join-Path $package 'ck-synapse-worker-cuda.exe'
    $manifest = Get-Content (Join-Path $package 'manifest.json') -Raw | ConvertFrom-Json
    if ((Get-FileHash $exe -Algorithm SHA256).Hash.ToLowerInvariant() -ne $manifest.worker_sha256) { throw 'Worker hash mismatch' }
    # The worker loads these three; the package holds and lists nothing else.
    $expected = 'cublas64_13.dll cublasLt64_13.dll cudart64_13.dll'
    $listed = ($manifest.runtime_files | ForEach-Object { $_.file } | Sort-Object) -join ' '
    $shipped = (Get-ChildItem $package -Recurse -File -Filter '*.dll' | ForEach-Object { $_.Name } | Sort-Object) -join ' '
    if ($listed -cne $expected) { throw "Unexpected DLLs in manifest.json: $listed" }
    if ($shipped -cne $expected) { throw "Unexpected DLLs in the package: $shipped" }
    foreach ($entry in $manifest.runtime_files) {
        if ((Get-FileHash (Join-Path $package $entry.file) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Hash mismatch: $($entry.file)" }
    }
    # Keep DLL lookup beside the extracted package while distinguishing this
    # smoke process from an installed worker. The attested file stays untouched.
    $devExe = Join-Path $package 'ckdev-synapse-worker-cuda.exe'
    New-Item -ItemType HardLink -Path $devExe -Target $exe | Out-Null
    $empty = Join-Path $root 'no-sidecars'
    New-Item -ItemType Directory $empty | Out-Null
    Copy-Item $exe (Join-Path $empty 'ckdev-synapse-worker-cuda.exe')
    # Another CUDA installation on the PATH must not reach the worker. These are
    # loadable DLLs, so a worker that searched the PATH would accept them here,
    # and in the package cublas64_13.dll could not import its functions from one.
    $decoys = Join-Path $root 'other-cuda'
    New-Item -ItemType Directory $decoys | Out-Null
    foreach ($entry in $manifest.runtime_files) { Copy-Item "$env:SystemRoot\System32\version.dll" (Join-Path $decoys $entry.file) }
    $env:PATH = "$decoys;$env:SystemRoot\System32;$env:SystemRoot"
    $isolatedExe = Join-Path $empty 'ckdev-synapse-worker-cuda.exe'
    $version = Invoke-Worker $isolatedExe '--version'
    if ($version.Code -ne 0 -or $version.Out -notmatch '^ck-synapse-worker-cuda ') { throw "No-DLL version failed: $($version.Err)" }
    # The hardware check asks for the driver first, and a build computer has none.
    # --probe-libraries needs no driver, so both cases are proved here: the refusal
    # without the DLLs, and that the packaged ones load.
    $missing = Invoke-Worker $isolatedExe '--probe-libraries'
    $missingFloor = $missing.Out | ConvertFrom-Json
    if ($missing.Code -ne 2 -or $missingFloor.status -ne 'refused' -or $missingFloor.code -ne 'cuda_runtime_missing:cublasLt64_13.dll') { throw "Missing-DLL refusal failed: $($missing.Code) $($missing.Out) $($missing.Err)" }
    $loaded = Invoke-Worker $devExe '--probe-libraries'
    if ($loaded.Code -ne 0) { throw "Packaged libraries didn't load: $($loaded.Code) $($loaded.Out) $($loaded.Err)" }
    $present = Invoke-Worker $devExe '--probe-floor'
    if ($present.Code -eq 0) {
        $floor = $present.Out | ConvertFrom-Json
        if ($floor.status -ne 'ok' -or $floor.code -ne 'ok' -or $floor.required.driver_api -ne 13020 -or $floor.observed.driver_api -lt 13020 -or $floor.observed.compute_capability.major -lt 7 -or ($floor.observed.compute_capability.major -eq 7 -and $floor.observed.compute_capability.minor -lt 5)) {
            throw 'GPU below owned-CUDA floor: driver API >= 13020 and compute capability >= 7.5 required'
        }
        Write-Output "PASS packaged GPU probe: $($present.Out.Trim())"
    } elseif ($RequireGpu) {
        throw "Packaged GPU probe failed: $($present.Code) $($present.Err)"
    } else {
        $floor = $present.Out | ConvertFrom-Json
        if ($present.Code -ne 2 -or $floor.status -ne 'refused' -or $floor.required.driver_api -ne 13020 -or $floor.code -notin @('cuda_no_driver', 'cuda_driver_too_old', 'cuda_compute_capability_too_low')) {
            throw "Packaged runtime resolution failed: $($present.Code) $($present.Out) $($present.Err)"
        }
        Write-Output "GPU execution not available on this runner: $($present.Out.Trim())"
    }
    Write-Output 'PASS archive notices and hashes, no-DLL version, missing-DLL refusal with decoys on the PATH, side-by-side runtime resolution'
} finally {
    $env:PATH = $savedPath
    Remove-Item $root -Recurse -Force
}
