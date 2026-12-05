' VectorTrade - Lightweight 4:00 PM Auto-Analysis Launcher
' Checks local Windows time: if time >= 16:00 (4:00 PM), invokes headless Python auto-analysis.
' Does NOT launch any web server and is NOT registered in Startup yet.

Option Explicit

Dim currentDt, currentHour
currentDt = Now
currentHour = Hour(currentDt)

' Ultra-lightweight guard: exit immediately before 4:00 PM without starting Python
If currentHour < 16 Then
    WScript.Quit 0
End If

Dim fso, shell, scriptDir, pythonExe, pyScript, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonExe = fso.BuildPath(scriptDir, ".venv\Scripts\python.exe")
If Not fso.FileExists(pythonExe) Then
    pythonExe = fso.BuildPath(scriptDir, ".venv\Scripts\pythonw.exe")
End If
pyScript = fso.BuildPath(scriptDir, "offline\auto_analysis.py")

If Not fso.FileExists(pyScript) Then
    WScript.Quit 1
End If

shell.CurrentDirectory = scriptDir
cmd = """" & pythonExe & """ """ & pyScript & """ --trigger VBS_4PM_CHECK"

' Window style 0 = hidden (no terminal popup); waitOnReturn = True
Dim exitCode
exitCode = shell.Run(cmd, 0, True)
WScript.Quit exitCode
