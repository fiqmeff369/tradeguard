; TradeGuard Studio per-user Windows installer
#define AppName "TradeGuard Studio"
#define AppVersion "0.4.0"
#define AppPublisher "TradeGuard Contributors"
#define AppExeName "TradeGuardStudio.exe"

[Setup]
AppId={{E9F3A9E2-58D2-4AF0-BACB-B2D6FA5BDEB8}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\TradeGuard Studio
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist\installer
OutputBaseFilename=TradeGuard-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\dist\TradeGuardStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\TradeGuard Studio"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\TradeGuard Studio"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Launch TradeGuard Studio"; Flags: postinstall nowait skipifsilent
