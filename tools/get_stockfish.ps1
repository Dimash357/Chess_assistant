# Кладёт Stockfish в папку engines: её приложение проверяет само, её же берёт сборка установщика.
# Версия и контрольная сумма закреплены: подменённый или повреждённый архив не распакуется.
param([string]$Destination = (Join-Path $PSScriptRoot "..\engines"))
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$tag = "sf_19"
$file = "stockfish-windows-x86-64-universal.zip"
$sha256 = "3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7"
$url = "https://github.com/official-stockfish/Stockfish/releases/download/$tag/$file"

$exe = Join-Path $Destination "stockfish\stockfish-windows-x86-64-universal.exe"
if (Test-Path $exe) { Write-Output "Stockfish уже есть: $exe"; exit 0 }

New-Item -ItemType Directory -Force $Destination | Out-Null
$zip = Join-Path ([IO.Path]::GetTempPath()) $file
Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
$got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($got -ne $sha256) {
    Remove-Item $zip
    throw "Контрольная сумма Stockfish не совпала: $got"
}
Expand-Archive $zip -DestinationPath $Destination -Force
Remove-Item $zip
if (-not (Test-Path $exe)) { throw "В архиве нет ожидаемого файла: $exe" }
Write-Output "Stockfish установлен: $exe"
