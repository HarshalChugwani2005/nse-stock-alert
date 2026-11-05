# Removes the scheduled task created by install_autostart.ps1 and stops a hidden engine.
$TaskName = "NSE Stock Alert"
$Root = Split-Path -Parent $PSScriptRoot
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($task) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed scheduled task '$TaskName'."
} else {
    Write-Host "No scheduled task '$TaskName' found."
}
# Hidden engine + dashboard processes started from this folder's venv
$venv = Join-Path $Root ".venv"
Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe' OR Name = 'python.exe'" |
    Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($venv, [StringComparison]::OrdinalIgnoreCase) -and $_.CommandLine -match 'app\.py|dashboard\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host "Stopped process $($_.ProcessId)" }
