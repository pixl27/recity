# Puts the current larp build and the launcher into the play folder (E:\larp\jeu by default), which
# builds and tests in E:\larp\target leave alone. Run again to update the game the launcher starts.
#   install-jeu.ps1 [-Target E:\larp\target\release] [-Jeu E:\larp\jeu] [-Sdl E:\larp\sdl]
param(
  [string]$Target = 'E:\larp\target\release',
  [string]$Jeu = 'E:\larp\jeu',
  [string]$Sdl = 'E:\larp\sdl',
  [string]$Src = (Split-Path -Parent $PSScriptRoot),
  # The extracted release of dlssg_for_sm86 (github.com/sdli1995/dlssg_for_sm86): DLSS frame generation on
  # RTX 30 / 20. Left out when the folder is not there.
  [string]$Dlssg = 'E:\larp\dl\dlssg_sm86\x'
)
$ErrorActionPreference = 'Stop'
$larp = Join-Path $Jeu 'larp'
if (Get-Process larp -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$larp\*" }) { throw 'larp runs from the play folder: close the game first' }
New-Item -ItemType Directory -Force $larp | Out-Null

Copy-Item (Join-Path $Target 'larp.exe') $larp -Force
foreach ($f in 'nvngx_dlss.dll') { if (Test-Path (Join-Path $Target $f)) { Copy-Item (Join-Path $Target $f) $larp -Force } }
if (Test-Path (Join-Path $Target 'fsr')) { Copy-Item (Join-Path $Target 'fsr') $larp -Recurse -Force }
# The Agility SDK runtime larp.exe names in its D3D12SDKPath export (.\D3D12\).
if (Test-Path (Join-Path $Target 'D3D12')) { Copy-Item (Join-Path $Target 'D3D12') $larp -Recurse -Force }
if (Test-Path (Join-Path $Sdl 'SDL3.dll')) { Copy-Item (Join-Path $Sdl 'SDL3.dll') $larp -Force; Copy-Item (Join-Path $Sdl 'LICENSE.txt') (Join-Path $larp 'SDL3-LICENSE.txt') -Force }
# The replacement shaders apps/larp/build.rs compiles into the source tree's target\.
$replace = Join-Path $Src 'target\shader-replace'
if (Test-Path $replace) {
  $to = Join-Path $larp 'shader-replace'
  if (Test-Path $to) { Remove-Item $to -Recurse -Force }
  Copy-Item $replace $to -Recurse
}

# dlssg_for_sm86: its proxy as winmm.dll (larp.exe imports winmm.dll, not version.dll, and loads one beside
# it first), its INI (kept when already there: the player may have changed it) and its dlssg_sm86\ folder.
# NGX looks for nvngx_dlssg.dll in larp.exe's folder before it asks for the feature (FeatureNotFound
# without it), so the release's own NVIDIA file goes there too; the proxy loads its copy in its place.
if (Test-Path (Join-Path $Dlssg 'dlssg_sm86\backend\sm86_backend.dll')) {
  Copy-Item (Join-Path $Dlssg 'alternatives\winmm.dll') (Join-Path $larp 'winmm.dll') -Force
  $ini = Join-Path $larp 'dlssg_sm86.ini'
  if (-not (Test-Path $ini)) { Copy-Item (Join-Path $Dlssg 'dlssg_sm86.ini') $ini }
  robocopy (Join-Path $Dlssg 'dlssg_sm86') (Join-Path $larp 'dlssg_sm86') /E /XD logs capture /NJH /NJS /NFL /NDL /NP | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "robocopy dlssg_sm86: $LASTEXITCODE" }
  Copy-Item (Join-Path $Dlssg 'dlssg_sm86\runtime\nvngx_dlssg.dll') (Join-Path $larp 'nvngx_dlssg.dll') -Force
}

$launcher = Join-Path $Src 'tools\launcher'
dotnet publish $launcher -c Release -r win-x64 --self-contained false -p:PublishSingleFile=true -o $Jeu -nologo -v q
if ($LASTEXITCODE) { throw "dotnet publish: $LASTEXITCODE" }
Remove-Item (Join-Path $Jeu '*.pdb') -ErrorAction SilentlyContinue

$built = (Get-Item (Join-Path $Target 'larp.exe')).LastWriteTime.ToString('yyyy-MM-dd HH:mm')
$branch = git -C $Src branch --show-current
"larp.exe from $Target, built $built (source tree on $branch)`ninstalled $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Set-Content -Encoding utf8 (Join-Path $Jeu 'VERSION.txt')
Get-ChildItem $Jeu, $larp | Select-Object FullName, Length | Format-Table -AutoSize | Out-String -Width 200
