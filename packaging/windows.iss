[Setup]
AppId=KCIA.arusyukuhai
AppName=KCIA
AppVersion={#Version}
DefaultDirName={localappdata}\Programs\KCIA
DefaultGroupName=KCIA
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=KCIA-{#Version}-windows-x64-setup
Compression=lzma2
SolidCompression=no
SetupIconFile={#SourceDir}\KCIA.ico
UninstallDisplayIcon={app}\KCIA.exe
CloseApplications=yes
[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\KCIA"; Filename: "{app}\KCIA.exe"
Name: "{userdesktop}\KCIA"; Filename: "{app}\KCIA.exe"
[Run]
Filename: "{app}\KCIA.exe"; Description: "Launch KCIA"; Flags: nowait postinstall skipifsilent
