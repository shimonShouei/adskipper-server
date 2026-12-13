<#
Registers a per-user scheduled task "AdSkipper server" (no admin needed):
  - at logon, and every 5 minutes as a safety net (a second copy exits at once: run_all.sh holds a lock)
  - runs hidden:  wsl.exe -d <Distro> -- bash -lc "exec <LinuxDir>/run_all.sh"
Remove with:  Unregister-ScheduledTask -TaskName 'AdSkipper server' -Confirm:$false
#>
param([string]$Distro = 'Ubuntu', [string]$LinuxDir = '~/adskipper_server', [string]$TaskName = 'AdSkipper server')
$cmd = "wsl.exe -d $Distro -- bash -lc 'exec $LinuxDir/run_all.sh'"
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command `"$cmd`""
$user = "$env:USERDOMAIN\$env:USERNAME"
$t1 = New-ScheduledTaskTrigger -AtLogOn -User $user
$t2 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
            -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($t1, $t2) -Settings $settings -Principal $principal -Force |
  Select-Object TaskName, State
