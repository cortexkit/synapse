param([Parameter(Mandatory)][string]$OsArch)
$ErrorActionPreference = 'Stop'

switch ($OsArch) {
    'windows-x64' {
        $download = 'windows/VulkanRT-X64-1.4.357.0-Installer.exe'
        $sha256 = '58a9edee599e06dac0485df9ea7767016cc137c776d5d95ae08301fff2def81c'
    }
    'windows-arm64' {
        $download = 'warm/VulkanRT-ARM64-1.4.357.0-Installer.exe'
        $sha256 = 'c43be5bf71efa409d2cd3e2a9fce2e930ee6b9f17c3da6ece62a8428780ab71e'
    }
    default { throw "Unsupported Vulkan runtime platform: $OsArch" }
}

# Use the system loader so smoke tests exercise the same lookup as shipped
# workers. Install LunarG's runtime if the runner has no loader already.
$loader = Join-Path $env:SystemRoot 'System32/vulkan-1.dll'
if (!(Test-Path -LiteralPath $loader -PathType Leaf)) {
    $installer = "$env:RUNNER_TEMP/VulkanRT.exe"
    curl.exe --fail --location --retry 3 --ssl-revoke-best-effort --output $installer "https://sdk.lunarg.com/sdk/download/1.4.357.0/$download"
    if ($LASTEXITCODE -ne 0) { throw 'Vulkan runtime download failed' }
    if ((Get-FileHash $installer -Algorithm SHA256).Hash -ne $sha256) { throw 'Vulkan runtime digest mismatch' }
    $p = Start-Process $installer -Wait -PassThru -ArgumentList '/S'
    if ($p.ExitCode -ne 0) { throw "Vulkan runtime installer exit $($p.ExitCode)" }
}
if (!(Test-Path -LiteralPath $loader -PathType Leaf)) { throw "Missing system Vulkan loader: $loader" }
Write-Output "Vulkan loader: $loader ($((Get-Item -LiteralPath $loader).VersionInfo.FileVersion))"
