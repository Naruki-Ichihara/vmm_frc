; Inno Setup Script for VMM-FRC (Virtual Microstructure Modeling for Fiber Reinforced Polymer Composites)
; Requires Inno Setup 6.x: https://jrsoftware.org/isinfo.php

#define MyAppName "VMM-FRC"
#define MyAppFullName "Virtual Microstructure Modeling for Fiber Reinforced Polymer Composites"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Naruki-Ichihara"
#define MyAppURL "https://github.com/Naruki-Ichihara/vmm-frc"
#define MyAppExeName "VMM-FRC.exe"

[Setup]
; Application information
AppId={{B8F5E3A1-2C4D-4E6F-8A0B-1C2D3E4F5A6B}
AppName={#MyAppFullName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppFullName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases

; Installation directories
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppFullName}
DisableProgramGroupPage=yes

; Output settings
OutputDir=installer_output
OutputBaseFilename=VMM-FRC_Setup_{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes

; Visual settings
WizardStyle=modern
SetupIconFile=assets\vmm_logo.ico
UninstallDisplayIcon={app}\{#MyAppExeName}

; Windows version requirements
MinVersion=10.0

; Privileges
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog

; Architecture
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

; License (uncomment if you have a license file)
; LicenseFile=LICENSE

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Components]
Name: "main"; Description: "VMM-FRC Application (required)"; Types: full compact custom; Flags: fixed
Name: "gpu"; Description: "GPU Support (NVIDIA CUDA 12) — requires Python in system PATH and ~400 MB download after install"; Types: full; ExtraDiskSpaceRequired: 419430400

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "quicklaunchicon"; Description: "{cm:CreateQuickLaunchIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked; OnlyBelowVersion: 6.1; Check: not IsAdminInstallMode

[Files]
; Main application files from PyInstaller output
Source: "dist\VMM-FRC\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Components: main
; GPU support helper script (always included so users can run it later)
Source: "enable_gpu.bat"; DestDir: "{app}"; Flags: ignoreversion; Components: main

[Icons]
Name: "{group}\{#MyAppFullName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppFullName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppFullName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon
Name: "{userappdata}\Microsoft\Internet Explorer\Quick Launch\{#MyAppFullName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: quicklaunchicon

[Run]
; Install CuPy GPU support if the user selected that component
Filename: "{app}\enable_gpu.bat"; Description: "Install GPU support now (cupy-cuda12x)"; \
    Flags: postinstall skipifsilent shellexec waituntilterminated; Components: gpu
; Launch the application
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppFullName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
// Check for Visual C++ Redistributable (optional, may be needed for some dependencies)
function VCRedistInstalled: Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(HKLM, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Version', Version);
end;

procedure InitializeWizard;
begin
  // Custom initialization if needed
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  // Add any pre-installation checks here
end;
