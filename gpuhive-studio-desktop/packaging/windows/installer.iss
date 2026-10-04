; Inno Setup Script for GPUHive Studio Desktop
; Generates: GPUHiveStudio-Setup-v1.3-x64.exe (Standalone Windows Installer)

#define MyAppName "GPUHive Studio"
#define MyAppVersion "1.3.0"
#define MyAppPublisher "GPUHive Research & Engineering"
#define MyAppURL "https://github.com/Selvarajah-Vinushaanth/GPUHive-RL"
#define MyAppExeName "GPUHiveStudio.exe"

[Setup]
; Unique application GUID
AppId={{E5A8F932-B892-4C9D-998F-5F6D82A9C021}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={localappdata}\Programs\GPUHiveStudio
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\..\LICENSE
PrivilegesRequired=lowest
OutputDir=..\..\dist-installer
OutputBaseFilename=GPUHiveStudio-Setup-v1.3-x64
SetupIconFile=..\..\static\img\gpuhive-icon.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "startmenuicon"; Description: "Create a Start Menu shortcut"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\dist\GPUHiveStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\static\img\gpuhive-icon.ico"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; IconFilename: "{app}\static\img\gpuhive-icon.ico"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
