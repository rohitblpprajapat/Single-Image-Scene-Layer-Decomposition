<#
.SYNOPSIS
Syncs this local repository to the Jetson AGX Orin (robotics@100.71.104.18), runs a command
under the isolated Orin NVMe environment, and pulls ./outputs back into this folder.
#>
param(
    [string]$RemoteHost = "robotics@100.71.104.18",
    [string]$Command = "pytest -q"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RemoteProj = "/media/robotics/trinetra/scene_layers/repo"

Write-Host "[orin_run] Syncing repo to $RemoteHost`:$RemoteProj ..."
ssh $RemoteHost "mkdir -p $RemoteProj/scene_layers $RemoteProj/configs $RemoteProj/scripts $RemoteProj/tests $RemoteProj/samples $RemoteProj/outputs"
scp -r "$RepoRoot\.gitignore" "$RepoRoot\pyproject.toml" "$RepoRoot\configs" "$RepoRoot\scene_layers" "$RepoRoot\scripts" "$RepoRoot\tests" "${RemoteHost}:${RemoteProj}/"

Write-Host "[orin_run] Executing remotely: $Command"
ssh $RemoteHost "cd $RemoteProj && /media/robotics/trinetra/scene_layers/.venv/bin/orin-python -m $Command"

Write-Host "[orin_run] Pulling outputs back to $RepoRoot\outputs ..."
New-Item -ItemType Directory -Force -Path "$RepoRoot\outputs" | Out-Null
scp -r "${RemoteHost}:${RemoteProj}/outputs/*" "$RepoRoot\outputs/" 2>$null
