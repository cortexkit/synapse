param([Parameter(Mandatory)][string]$OsArch)
$ErrorActionPreference = 'Stop'

switch ($OsArch) {
    'windows-x64' {
        $download = 'windows/vulkansdk-windows-X64-1.4.357.0.exe'
        $sha256 = '81f474711e9042f4cd22b31b2f7a8870db2e428b21586fb43dd80150be97310d'
    }
    'windows-arm64' {
        $download = 'warm/vulkansdk-windows-ARM64-1.4.357.0.exe'
        $sha256 = 'c10f18a9085018f66e1f50bd60623f17b7081faca165248de54f78728120f334'
    }
    default { throw "Unsupported Vulkan SDK platform: $OsArch" }
}

$installer = "$env:RUNNER_TEMP/vulkan.exe"
# Schannel can fail the handshake when the revocation server is unreachable.
# The digest check still verifies the downloaded installer before it runs.
curl.exe --fail --location --retry 3 --ssl-revoke-best-effort --output $installer "https://sdk.lunarg.com/sdk/download/1.4.357.0/$download"
if ($LASTEXITCODE -ne 0) { throw 'Vulkan download failed' }
if ((Get-FileHash $installer -Algorithm SHA256).Hash -ne $sha256) { throw 'Vulkan SDK digest mismatch' }
$sdk = "$env:RUNNER_TEMP/VulkanSDK/1.4.357.0"
$p = Start-Process $installer -Wait -PassThru -ArgumentList @('--root', $sdk, '--accept-licenses', '--default-answer', '--confirm-command', 'install')
if ($p.ExitCode -ne 0) { throw "Vulkan installer exit $($p.ExitCode)" }
foreach ($file in @('Bin/glslc.exe', 'Bin/vulkan-1.dll', 'Lib/vulkan-1.lib')) {
    if (!(Test-Path -LiteralPath (Join-Path $sdk $file) -PathType Leaf)) { throw "Missing Vulkan SDK file: $file" }
}
"VULKAN_SDK=$sdk" >> $env:GITHUB_ENV
# Also lets the protocol test's scratch hard links find the native loader.
"$sdk/Bin" >> $env:GITHUB_PATH
