; Установщик ChessVision AI (Inno Setup 7). Собирается из packaging/build.ps1.
#define Version ReadIni(SourcePath + "..\build\version.ini", "app", "version", "0")

[Setup]
AppId={{6B0E0C0B-6C55-4C0B-9E0B-6B8D0C6B57A1}
AppName=ChessVision AI
AppVersion={#Version}
AppPublisher=Katsuro
AppPublisherURL=https://github.com/Dimash357/Chess_assistant
DefaultDirName={autopf}\ChessVision AI
DefaultGroupName=ChessVision AI
DisableProgramGroupPage=yes
; ставится для текущего пользователя, права администратора не нужны
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
InfoBeforeFile=LICENSE-сборки.txt
SetupIconFile=chessvision.ico
UninstallDisplayIcon={app}\ChessVisionAI.exe
OutputDir=..\dist
OutputBaseFilename=ChessVisionAI-{#Version}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; остатки библиотек прежней версии не должны смешиваться с новыми
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\ChessVisionAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ChessVision AI"; Filename: "{app}\ChessVisionAI.exe"
Name: "{autodesktop}\ChessVision AI"; Filename: "{app}\ChessVisionAI.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ChessVisionAI.exe"; Description: "{cm:LaunchProgram,ChessVision AI}"; Flags: nowait postinstall skipifsilent
