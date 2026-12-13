<#
AdSkipper portable server - Windows launcher.
  Default (WSL present): runs run_all.sh inside WSL (server loop + userspace Tailscale Funnel), in the foreground.
     .\start.ps1 -Distro Ubuntu -LinuxDir '~/adskipper_server'
  -Native: no WSL. Creates .venv with Windows Python, then runs server.py on 8765 forever (restart on crash).
     Needs Python 3.12 and ffmpeg on PATH; publish it with the Windows Tailscale app:  tailscale funnel --bg 8765
#>
param(
  [string]$Distro = 'Ubuntu',
  [string]$LinuxDir = '~/adskipper_server',
  [switch]$Native,
  [int]$Port = 8765
)
$ErrorActionPreference = 'Continue'
if (-not $Native -and (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
  & wsl.exe -d $Distro -- bash -lc "exec $LinuxDir/run_all.sh"
  exit $LASTEXITCODE
}

# ---- native Windows mode
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $dir
New-Item -ItemType Directory -Force -Path logs, panns_data, .home\panns_data | Out-Null
$env:TZ = 'Asia/Jerusalem'
$py = Join-Path $dir '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
  & py -3.12 -m venv .venv
  & $py -m pip install -q --upgrade pip
  & $py -m pip install -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
}
$ckpt = Join-Path $dir 'panns_data\Cnn14_mAP=0.431.pth'
if (-not (Test-Path $ckpt)) {
  Invoke-WebRequest -Uri 'https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1' -OutFile "$ckpt.part"
  Move-Item "$ckpt.part" $ckpt
}
$env:HOME = Join-Path $dir '.home'; $env:USERPROFILE_SAVED = $env:USERPROFILE
$env:ADSKIPPER_PANNS_CKPT = $ckpt
while ($true) {
  Add-Content logs\server.log "$(Get-Date -Format s) starting server on :$Port"
  $p = Start-Process -FilePath $py -ArgumentList @('server.py', '--port', "$Port") -NoNewWindow -PassThru `
        -RedirectStandardOutput logs\server.out.log -RedirectStandardError logs\server.err.log
  $p.Id | Set-Content logs\server.pid
  $p.WaitForExit()
  Add-Content logs\server.log "$(Get-Date -Format s) server exited $($p.ExitCode) -> restart in 5 s"
  Start-Sleep -Seconds 5
}
