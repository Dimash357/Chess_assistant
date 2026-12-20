# Собирает автономную программу и установщик: dist\ChessVisionAI-<версия>-setup.exe
#
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#
# Нужен только Python 3.12. Всё остальное ставится в папки build и engines внутри проекта;
# Stockfish и Inno Setup скачиваются с их страниц на GitHub и сверяются с контрольной суммой.
param([switch]$SkipInstaller)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

function Invoke-Step([string]$name, [scriptblock]$body) {
    Write-Output "== $name"
    & $body
    if ($LASTEXITCODE) { throw "Шаг «$name» завершился с кодом $LASTEXITCODE" }
}

$venv = Join-Path $root "build\venv"
$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    New-Item -ItemType Directory -Force (Join-Path $root "build") | Out-Null
    # python из PATH, если это 3.12 (так на GitHub Actions), иначе через запускатель py
    $found = ""
    if (Get-Command python -ErrorAction SilentlyContinue) { $found = python -c "import sys; print('%d.%d' % sys.version_info[:2])" }
    if ($found -eq "3.12") { Invoke-Step "Чистое окружение" { python -m venv $venv } }
    else { Invoke-Step "Чистое окружение" { py -3.12 -m venv $venv } }
}
Invoke-Step "Зависимости" { & $python -m pip install --quiet --disable-pip-version-check -r requirements.txt "anthropic>=0.70" "pyinstaller==6.22.3" }
Invoke-Step "Stockfish" { & (Join-Path $root "tools\get_stockfish.ps1") }
Invoke-Step "Версия" { & $python packaging\prepare.py version }
Invoke-Step "PyInstaller" { & $python -m PyInstaller --noconfirm --clean --log-level WARN --distpath dist --workpath build\pyinstaller packaging\chessvision.spec }

$app = Join-Path $root "dist\ChessVisionAI"
New-Item -ItemType Directory -Force (Join-Path $app "engines\stockfish") | Out-Null
Copy-Item (Join-Path $root "engines\stockfish\stockfish-windows-x86-64-universal.exe") (Join-Path $app "engines\stockfish")
foreach ($f in "AUTHORS", "Copying.txt") { Copy-Item (Join-Path $root "engines\stockfish\$f") (Join-Path $app "engines\stockfish") }
Invoke-Step "Лицензии" { & $python packaging\prepare.py licenses }

# собранная программа проверяет себя сама: без этого пропавший файл заметил бы только пользователь
$report = Join-Path $root "build\self-test.json"
if (Test-Path $report) { Remove-Item $report }
$p = Start-Process (Join-Path $app "ChessVisionAI.exe") -ArgumentList "--self-test", "`"$report`"" -Wait -PassThru
if (Test-Path $report) { Get-Content $report -Encoding UTF8 | Where-Object { $_ -notmatch '"trace"' } }
if ($p.ExitCode -ne 0) { throw "Самопроверка сборки не прошла (код $($p.ExitCode))" }
if ($SkipInstaller) { exit 0 }

$inno = Join-Path $root "build\innosetup"
$iscc = Join-Path $inno "ISCC.exe"
if (-not (Test-Path $iscc)) {
    $setup = Join-Path $root "build\innosetup-7.1.1-x64.exe"
    Invoke-WebRequest "https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe" -OutFile $setup -UseBasicParsing
    $got = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
    if ($got -ne "8a5a6711c3766a6e5fb74f280ba0e3551e719ce94538d901fdbd1f8f9920b3f0") { Remove-Item $setup; throw "Контрольная сумма Inno Setup не совпала: $got" }
    # переносимая копия внутри build: в систему ничего не устанавливается
    Start-Process $setup -ArgumentList "/PORTABLE=1", "/CURRENTUSER", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/DIR=`"$inno`"" -Wait
    if (-not (Test-Path $iscc)) { throw "Inno Setup не распаковался в $inno" }
}
Invoke-Step "Установщик" { & $iscc /Qp packaging\installer.iss }
$out = Get-ChildItem dist\ChessVisionAI-*-setup.exe | Sort-Object LastWriteTime | Select-Object -Last 1
Write-Output ("Готово: {0} ({1:N0} МБ)" -f $out.FullName, ($out.Length / 1MB))
$sum = (Get-FileHash $out.FullName -Algorithm SHA256).Hash.ToLower()
# формат sha256sum: «сумма  имя файла»
[IO.File]::WriteAllText("$($out.FullName).sha256", "$sum  $($out.Name)`n")
Write-Output "SHA256: $sum"
