# Registers a Windows Scheduled Task that runs the alert engine hidden (no console window):
#   * when you log on, and
#   * every weekday at 08:50 (restarts it if it had stopped; a second copy exits immediately).
# The dashboard keeps running at http://localhost:8501. Logs: logs\app.log
# Remove with scripts\uninstall_autostart.ps1
$ErrorActionPreference = "Stop"
$TaskName = "NSE Stock Alert"
$Root = Split-Path -Parent $PSScriptRoot
$PyW = Join-Path $Root ".venv\Scripts\pythonw.exe"

if (-not (Test-Path $PyW)) {
    Write-Host "No .venv found. Run start.bat once first (it installs everything), then run this again."
    exit 1
}

$action = New-ScheduledTaskAction -Execute $PyW -Argument "app.py start --no-browser" -WorkingDirectory $Root
$triggers = @(
    (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME),
    (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 08:50)
)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings `
    -Principal $principal -Description "NSE Stock Alert engine + dashboard ($Root)" -Force | Out-Null

Write-Host "Installed scheduled task '$TaskName'."
Write-Host "It starts at logon and on weekdays at 08:50, hidden. Dashboard: http://localhost:8501"
$answer = Read-Host "Start it now? (y/n)"
if ($answer -match '^[yY]') {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Started. Telegram will confirm within a minute (the first time each day)."
}
