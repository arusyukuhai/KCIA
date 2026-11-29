param([Parameter(Mandatory=$true)][string]$Bundle)
$ErrorActionPreference = 'Stop'
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (!(Test-Path $csc)) { throw 'C# compiler unavailable' }
& $csc /nologo /target:winexe "/win32icon:$PSScriptRoot\kcia-icon.ico" /reference:System.Windows.Forms.dll "/out:$Bundle\KCIA.exe" "$PSScriptRoot\windows_launcher.cs"
if ($LASTEXITCODE -ne 0) { throw 'KCIA launcher compilation failed' }
