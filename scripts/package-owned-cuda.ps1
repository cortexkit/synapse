param(
    [Parameter(Mandatory)][string]$Worker,
    [Parameter(Mandatory)][string[]]$RuntimeComponents,
    [Parameter(Mandatory)][string]$Notices,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
# Exactly the DLLs the worker loads. NVIDIA's archives carry others, and a new
# toolkit may add more; those stay out until the worker uses them.
$runtimeDlls = @('cublasLt64_13.dll', 'cublas64_13.dll', 'cudart64_13.dll')
$stage = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory $stage | Out-Null
try {
    Copy-Item $Worker (Join-Path $stage 'ck-synapse-worker-cuda.exe')
    Copy-Item -LiteralPath $Notices -Destination (Join-Path $stage 'THIRD-PARTY-NOTICES.md')
    $entries = @()
    foreach ($component in $RuntimeComponents) {
        $root = (Resolve-Path $component).Path
        $dlls = @(Get-ChildItem $root -Recurse -File -Filter '*.dll')
        if (!$dlls.Count) { throw "No runtime DLLs in $root" }
        foreach ($file in $dlls) {
            if ($file.Name -cnotin $runtimeDlls) { Write-Output "Not packaged: $($file.Name)"; continue }
            $destination = Join-Path $stage $file.Name
            if (Test-Path $destination) { throw "Duplicate runtime filename: $($file.Name)" }
            Copy-Item $file.FullName $destination
            $entries += [ordered]@{
                file = $file.Name
                sha256 = (Get-FileHash $destination -Algorithm SHA256).Hash.ToLowerInvariant()
                component = Split-Path $root -Leaf
                source = $file.FullName.Substring($root.Length + 1).Replace('\', '/')
            }
        }
        $licenseDir = Join-Path $stage ('licenses/' + (Split-Path $root -Leaf))
        New-Item -ItemType Directory -Force $licenseDir | Out-Null
        $licenses = @(Get-ChildItem $root -Recurse -File | Where-Object { $_.Name -match '^(LICENSE|EULA|COPYING)' })
        if (!$licenses.Count) { throw "Missing redistribution license in $root" }
        foreach ($license in $licenses) {
            $destination = Join-Path $licenseDir $license.FullName.Substring($root.Length + 1)
            New-Item -ItemType Directory -Force (Split-Path $destination) | Out-Null
            Copy-Item $license.FullName $destination
        }
    }
    foreach ($name in $runtimeDlls) {
        if (!(Test-Path (Join-Path $stage $name) -PathType Leaf)) { throw "Missing runtime DLL: $name" }
    }
    [ordered]@{
        schema = 1
        worker_sha256 = (Get-FileHash (Join-Path $stage 'ck-synapse-worker-cuda.exe') -Algorithm SHA256).Hash.ToLowerInvariant()
        runtime_files = $entries
        driver = 'System-installed NVIDIA driver; not bundled'
    } | ConvertTo-Json -Depth 5 | ForEach-Object {
        # Write UTF-8 without a byte-order mark. Windows PowerShell 5.1's
        # `Set-Content -Encoding UTF8` prepends one, and the certification
        # runner's JSON parser refuses the manifest at column 1.
        [IO.File]::WriteAllText((Join-Path $stage 'manifest.json'), $_, (New-Object Text.UTF8Encoding $false))
    }
    Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $Output -Force
    Get-FileHash $Output -Algorithm SHA256
} finally { Remove-Item $stage -Recurse -Force }
