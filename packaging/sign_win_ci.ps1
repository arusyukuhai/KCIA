param([Parameter(Mandatory=$true)][string]$Stage,[Parameter(Mandatory=$true)][string]$Out)
$ErrorActionPreference = 'Stop'
foreach ($name in @('KCIA_AZURE_SIGN_ENDPOINT','KCIA_AZURE_SIGN_ACCOUNT','KCIA_AZURE_SIGN_PROFILE')) {
    if (![Environment]::GetEnvironmentVariable($name)) { throw "Missing $name" }
}
if ($env:KCIA_AZURE_SIGN_ENDPOINT -notmatch '^https://[a-zA-Z0-9-]+\.codesigning\.azure\.net/?$') { throw 'Invalid Azure endpoint' }
$root = Join-Path $env:RUNNER_TEMP ('kcia-sign-' + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $root | Out-Null
try {
    # Official Microsoft packages, resolved on the ephemeral runner.
    & nuget.exe install Microsoft.ArtifactSigning.Client -ExcludeVersion -OutputDirectory $root -NonInteractive -Source https://api.nuget.org/v3/index.json
    if ($LASTEXITCODE -ne 0) { throw 'Artifact Signing client installation failed' }
    $dlib = @(Get-ChildItem "$root\Microsoft.ArtifactSigning.Client" -Recurse -File -Filter Azure.CodeSigning.Dlib.dll | Where-Object { $_.FullName -match '[\\/]x64[\\/]' })
    if ($dlib.Count -ne 1) { throw 'Expected one x64 Artifact Signing dlib' }
    $sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    $sign = @(Get-ChildItem $sdk -Directory | Where-Object { $_.Name -match '^10\.\d+\.\d+\.\d+$' } | Sort-Object { [version]$_.Name } -Descending | ForEach-Object { Join-Path $_.FullName 'x64\signtool.exe' } | Where-Object { Test-Path $_ })
    if (!$sign.Count) { throw 'Windows SDK x64 SignTool missing' }
    if (!(dotnet --list-runtimes | Select-String '^Microsoft.NETCore.App 8\.')) { throw '.NET 8 runtime required by Artifact Signing' }
    $env:KCIA_SIGNTOOL = $sign[0]
    $env:KCIA_SIGN_DLIB = $dlib[0].FullName
    $env:KCIA_SIGN_METADATA = Join-Path $root 'metadata.json'
    @{Endpoint=$env:KCIA_AZURE_SIGN_ENDPOINT; CodeSigningAccountName=$env:KCIA_AZURE_SIGN_ACCOUNT; CertificateProfileName=$env:KCIA_AZURE_SIGN_PROFILE; ExcludeCredentials=@('EnvironmentCredential','WorkloadIdentityCredential','ManagedIdentityCredential','SharedTokenCacheCredential','VisualStudioCredential','VisualStudioCodeCredential','AzurePowerShellCredential','AzureDeveloperCliCredential','InteractiveBrowserCredential')} | ConvertTo-Json | Set-Content -Path $env:KCIA_SIGN_METADATA -Encoding ascii
    & python packaging/build_desktop.py --finish $Stage --out $Out --signed
    if ($LASTEXITCODE -ne 0) { throw 'Signed Windows build failed' }
} finally {
    Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue
    Remove-Item Env:KCIA_SIGNTOOL,Env:KCIA_SIGN_DLIB,Env:KCIA_SIGN_METADATA -ErrorAction SilentlyContinue
}
