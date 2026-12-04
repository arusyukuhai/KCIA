[Setup]
AppId=KCIA.arusyukuhai
AppName=KCIA
SetupIconFile=kcia-icon.ico
AppVersion={#Version}
DefaultDirName={localappdata}\Programs\KCIA
DefaultGroupName=KCIA
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=KCIA-{#Version}-windows-x64-runtime
Compression=lzma2
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
UninstallDisplayIcon={app}\KCIA.exe
CloseApplications=yes
#ifdef SignedRelease
SignTool=KCIASign
SignedUninstaller=yes
SignedUninstallerDir={#SourceDir}\..\signed-uninstallers
#endif
; The runtime is owned by the installer, not the user data store.
[InstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\KCIA"; Filename: "{app}\KCIA.exe"
Name: "{userdesktop}\KCIA"; Filename: "{app}\KCIA.exe"
[Run]
Filename: "{app}\KCIA.exe"; Description: "Launch KCIA"; Flags: nowait postinstall skipifsilent
