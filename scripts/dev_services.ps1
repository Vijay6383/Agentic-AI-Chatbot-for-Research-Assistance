<#
.SYNOPSIS
  Start, stop or check Postgres (port 5433) and Qdrant (port 6333) for local development.
.EXAMPLE
  .\scripts\dev_services.ps1 start
  .\scripts\dev_services.ps1 status
  .\scripts\dev_services.ps1 stop
.NOTES
  Uses the programs unpacked in .local\ (never downloads anything). Both services
  listen on 127.0.0.1 only. The password "assistant" is a local development value.
  For testing the script itself, these environment variables can be set:
  DEV_SERVICES_STATE (folder for data, logs and the process record, default .local),
  DEV_SERVICES_PG_PORT, DEV_SERVICES_QDRANT_PORT (Qdrant also uses that port + 1 for
  gRPC), DEV_SERVICES_PG_CTL (path of the pg_ctl program), DEV_SERVICES_QDRANT_EXE (path of
  the Qdrant program) and DEV_SERVICES_START_DELAY (seconds to wait before a program starts).
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Local = Join-Path $Root '.local'
$PgBin = Join-Path $Local 'postgres\pgsql\bin'
$QdrantExe = Join-Path $Local 'qdrant\qdrant.exe'
if ($env:DEV_SERVICES_QDRANT_EXE) { $QdrantExe = $env:DEV_SERVICES_QDRANT_EXE }
$State = $Local
if ($env:DEV_SERVICES_STATE) { $State = [System.IO.Path]::GetFullPath($env:DEV_SERVICES_STATE) }
$DataDir = Join-Path $State 'data'
$PgData = Join-Path $DataDir 'postgres'
$QdrantData = Join-Path $DataDir 'qdrant'
$LogDir = Join-Path $State 'logs'
$PidFile = Join-Path $DataDir 'services.json'
$PgCtl = Join-Path $PgBin 'pg_ctl.exe'
if ($env:DEV_SERVICES_PG_CTL) { $PgCtl = $env:DEV_SERVICES_PG_CTL }

$PgPort = 5433
if ($env:DEV_SERVICES_PG_PORT) { $PgPort = [int]$env:DEV_SERVICES_PG_PORT }
$QdrantPort = 6333
if ($env:DEV_SERVICES_QDRANT_PORT) { $QdrantPort = [int]$env:DEV_SERVICES_QDRANT_PORT }
$QdrantGrpcPort = $QdrantPort + 1
$DbName = 'assistant'
$DbUser = 'assistant'
$DbPassword = 'assistant'

# Run a program and return its exit code and output. In Windows PowerShell 5.1 a line
# on stderr would otherwise become a terminating error under ErrorActionPreference Stop.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $code = -1
    $out = @()
    try {
        $out = @(& $Exe @Arguments 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
    }
    catch {
        $out = @("$_")
    }
    finally {
        $ErrorActionPreference = $old
    }
    return [pscustomobject]@{ Code = $code; Output = $out }
}

function Show-MissingDownloads {
    $missing = @()
    if (-not (Test-Path (Join-Path $PgBin 'pg_ctl.exe'))) {
        $missing += "Postgres 17 binaries (zip from https://www.enterprisedb.com/download-postgresql-binaries) -> unpack so that $PgBin\pg_ctl.exe exists"
    }
    if (-not (Test-Path $QdrantExe)) {
        $missing += "Qdrant 1.20.4 for Windows (qdrant-x86_64-pc-windows-msvc.zip from https://github.com/qdrant/qdrant/releases) -> put qdrant.exe at $QdrantExe"
    }
    if ($missing.Count -gt 0) {
        Write-Host 'Some programs are missing. Download these (nothing is downloaded for you):'
        $missing | ForEach-Object { Write-Host "  - $_" }
        exit 1
    }
}

function Test-PortInUse([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect('127.0.0.1', $Port)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

# The record of what this script started. An unreadable file counts as "no record".
function Read-Recorded {
    if (-not (Test-Path $PidFile)) { return $null }
    try {
        $data = Get-Content $PidFile -Raw | ConvertFrom-Json
        if ($null -eq $data) { throw 'empty' }
        return $data
    }
    catch {
        Write-Host "Note: $PidFile could not be read, so it is treated as empty. Programs started earlier by this script may still be running."
        return $null
    }
}

# A recorded process counts only if the id AND the start time still match.
# If the start time cannot be read (for example a protected process), it is not ours.
function Get-OurProcess($Entry) {
    if ($null -eq $Entry) { return $null }
    try {
        $p = Get-Process -Id ([int]$Entry.pid) -ErrorAction Stop
        if ($p.StartTime.ToUniversalTime().ToString('o') -ne $Entry.started) { return $null }
        return $p
    }
    catch {
        return $null
    }
}

function Write-Recorded($Data) {
    New-Item -ItemType Directory -Force $DataDir | Out-Null
    if ($Data.Count -eq 0) {
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        return
    }
    $tmp = "$PidFile.tmp"
    $Data | ConvertTo-Json -Depth 4 | Set-Content -Path $tmp -Encoding ASCII
    Move-Item -Path $tmp -Destination $PidFile -Force
}

function Get-RecordedTable {
    $data = @{}
    $old = Read-Recorded
    if ($null -ne $old) {
        foreach ($prop in $old.PSObject.Properties) { $data[$prop.Name] = $prop.Value }
    }
    return $data
}

function Save-Recorded([string]$Name, $Process) {
    $data = Get-RecordedTable
    $data[$Name] = @{ pid = $Process.Id; started = $Process.StartTime.ToUniversalTime().ToString('o') }
    Write-Recorded $data
}

function Test-PostgresReady {
    $r = Invoke-Native (Join-Path $PgBin 'pg_isready.exe') @('-h', '127.0.0.1', '-p', "$PgPort")
    return ($r.Code -eq 0)
}

function Test-QdrantReady {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$QdrantPort/readyz" -UseBasicParsing -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

function Get-ServiceStates {
    $recorded = Read-Recorded
    $pg = Get-OurProcess $recorded.postgres
    $qd = Get-OurProcess $recorded.qdrant
    return @{ recorded = $recorded; pg = $pg; qd = $qd }
}

# Print an error, say which services are still running, and exit.
function Stop-WithError([string]$Message) {
    Write-Host "ERROR: $Message"
    $s = Get-ServiceStates
    $running = @()
    if ($null -ne $s.pg) { $running += "postgres (pid $($s.pg.Id))" }
    if ($null -ne $s.qd) { $running += "qdrant (pid $($s.qd.Id))" }
    if ($running.Count -gt 0) {
        Write-Host ("Still running, started by this script: " + ($running -join ', ') + '. Run "stop" to stop them.')
    }
    else {
        Write-Host 'Nothing started by this script is still running.'
    }
    exit 1
}

# Wait until Check passes. Fails at once if any watched process has exited.
function Wait-Until([scriptblock]$Check, [string]$Name, $Watch, [int]$Seconds = 60) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if (& $Check) { return }
        foreach ($w in $Watch) {
            if ($null -ne $w.Process -and $w.Process.HasExited) {
                Stop-WithError "$($w.Name) stopped right after starting (exit code $($w.Process.ExitCode)). See $($w.Hint)"
            }
        }
        Start-Sleep -Milliseconds 300
    }
    $hint = ($Watch | Where-Object { $_.Name -eq $Name }).Hint
    Stop-WithError "$Name did not answer within $Seconds seconds. See $hint"
}

function Initialize-Postgres {
    if (Test-Path (Join-Path $PgData 'PG_VERSION')) { return }
    New-Item -ItemType Directory -Force $PgData | Out-Null
    $pwFile = Join-Path $DataDir 'pg_password.tmp'
    Set-Content -Path $pwFile -Value $DbPassword -Encoding ASCII
    try {
        $r = Invoke-Native (Join-Path $PgBin 'initdb.exe') @('-D', $PgData, '-U', $DbUser, '-E', 'UTF8', '--locale=C', '--auth=scram-sha-256', "--pwfile=$pwFile")
        if ($r.Code -ne 0) {
            $details = ($r.Output | Select-Object -Last 3) -join ' '
            Stop-WithError "initdb failed. Delete $PgData and try again. Details: $details"
        }
    }
    finally {
        Remove-Item $pwFile -Force -ErrorAction SilentlyContinue
    }
}

function New-DatabaseIfMissing {
    $env:PGPASSWORD = $DbPassword
    try {
        $r = Invoke-Native (Join-Path $PgBin 'psql.exe') @('-h', '127.0.0.1', '-p', "$PgPort", '-U', $DbUser, '-d', 'postgres', '-tA', '-c', "SELECT 1 FROM pg_database WHERE datname = '$DbName'")
        if ($r.Code -ne 0) { Stop-WithError "could not ask Postgres about the $DbName database: $($r.Output -join ' ')" }
        if ((($r.Output -join '').Trim()) -ne '1') {
            $c = Invoke-Native (Join-Path $PgBin 'createdb.exe') @('-h', '127.0.0.1', '-p', "$PgPort", '-U', $DbUser, $DbName)
            if ($c.Code -ne 0) { Stop-WithError "could not create the $DbName database: $($c.Output -join ' ')" }
        }
    }
    finally {
        Remove-Item Env:\PGPASSWORD -ErrorAction SilentlyContinue
    }
}

# Start a program that keeps running after this script ends, and return its process.
# Start-Process would hand the new program this script's open handles, among them the pipe
# that carries this script's output. A caller reading that pipe (a shell pipeline, captured
# output) would then wait for as long as the program runs. A process made through WMI
# inherits nothing, so the output goes to log files through cmd.exe instead.
function Start-Detached([string]$Exe, [string]$Arguments, [hashtable]$Environment, [string]$OutLog, [string]$ErrLog, [string]$Name, [int]$Seconds = 60) {
    $sets = ($Environment.GetEnumerator() | ForEach-Object { "set `"$($_.Key)=$($_.Value)`" && " }) -join ''
    if ($env:DEV_SERVICES_START_DELAY) { $sets = "ping -n $([int]$env:DEV_SERVICES_START_DELAY + 1) 127.0.0.1 > nul && " + $sets } # for testing
    $inner = "$sets`"$Exe`" $Arguments > `"$OutLog`" 2> `"$ErrLog`""
    $created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = "cmd.exe /d /s /c `"$inner`""
        CurrentDirectory = $State
    }
    if ($created.ReturnValue -ne 0) { Stop-WithError "could not start $Name (WMI error $($created.ReturnValue))" }
    $shell = Get-Process -Id $created.ProcessId
    $null = $shell.Handle # keep the handle so the exit code can be read later
    $hint = "$ErrLog and $OutLog"
    # cmd.exe waits for the program; the program itself is what has to be recorded and stopped,
    # so keep looking for it for as long as cmd.exe runs. cmd.exe is never returned.
    $file = [System.IO.Path]::GetFileName($Exe)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($shell.Id) AND Name='$file'" | Select-Object -First 1
        if ($null -ne $child) {
            try {
                $program = Get-Process -Id $child.ProcessId -ErrorAction Stop
                $null = $program.Handle
                return $program
            }
            catch { } # it ended between the two calls; handled below with the exit code
        }
        if ($shell.HasExited) { break }
        Start-Sleep -Milliseconds 100
    }
    if (-not $shell.HasExited) {
        # Never found: end what was started, including any child, then say so.
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($shell.Id)" | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Stop-Process -Id $shell.Id -Force -ErrorAction SilentlyContinue
        Stop-WithError "$Name did not start within $Seconds seconds. See $hint"
    }
    Stop-WithError "$Name stopped right after starting (exit code $($shell.ExitCode)). See $hint"
}

function Start-Services {
    Show-MissingDownloads
    New-Item -ItemType Directory -Force $DataDir, $QdrantData, $LogDir | Out-Null
    $s = Get-ServiceStates
    $pg = $s.pg
    $qd = $s.qd

    # Check every port before anything starts, so a refusal changes nothing.
    $busy = @()
    if ($null -eq $pg -and (Test-PortInUse $PgPort)) { $busy += "$PgPort (Postgres)" }
    if ($null -eq $qd) {
        if (Test-PortInUse $QdrantPort) { $busy += "$QdrantPort (Qdrant)" }
        if (Test-PortInUse $QdrantGrpcPort) { $busy += "$QdrantGrpcPort (Qdrant gRPC)" }
    }
    if ($busy.Count -gt 0) {
        Stop-WithError ("port(s) already used by another program: " + ($busy -join ', ') + '. Stop that program or free the port, then run start again. Nothing was changed.')
    }

    $pgProc = $pg
    if ($null -eq $pg) {
        Initialize-Postgres
        $pgProc = Start-Detached (Join-Path $PgBin 'postgres.exe') "-D `"$PgData`" -p $PgPort -c listen_addresses=127.0.0.1" @{} `
            (Join-Path $LogDir 'postgres.out.log') (Join-Path $LogDir 'postgres.log') 'Postgres'
        Save-Recorded 'postgres' $pgProc
    }
    $qdProc = $qd
    if ($null -eq $qd) {
        # The \\?\ form lifts Windows' 260-character path limit; without it Qdrant cannot
        # create the indexes of a collection with a long name.
        $QdrantFull = '\\?\' + [System.IO.Path]::GetFullPath($QdrantData)
        $qdProc = Start-Detached $QdrantExe '' @{
            QDRANT__SERVICE__HOST            = '127.0.0.1'
            QDRANT__SERVICE__HTTP_PORT       = "$QdrantPort"
            QDRANT__SERVICE__GRPC_PORT       = "$QdrantGrpcPort"
            QDRANT__STORAGE__STORAGE_PATH    = $QdrantFull
            QDRANT__STORAGE__SNAPSHOTS_PATH  = ($QdrantFull + '\snapshots')
            QDRANT__TELEMETRY_DISABLED       = 'true'
        } (Join-Path $LogDir 'qdrant.log') (Join-Path $LogDir 'qdrant.err.log') 'Qdrant'
        Save-Recorded 'qdrant' $qdProc
    }

    $pgWatch = @{ Name = 'Postgres'; Process = $pgProc; Hint = (Join-Path $LogDir 'postgres.log') }
    $qdWatch = @{ Name = 'Qdrant'; Process = $qdProc; Hint = ((Join-Path $LogDir 'qdrant.err.log') + ' and ' + (Join-Path $LogDir 'qdrant.log')) }
    Wait-Until { Test-PostgresReady } 'Postgres' @($pgWatch, $qdWatch)
    New-DatabaseIfMissing
    Wait-Until { Test-QdrantReady } 'Qdrant' @($pgWatch, $qdWatch)
    Show-Status
}

function Show-Status {
    $s = Get-ServiceStates
    $pgState = 'stopped'
    if (Test-PostgresReady) { $pgState = 'running' }
    $qdState = 'stopped'
    if (Test-QdrantReady) { $qdState = 'running' }
    $pgPid = ''
    if ($null -ne $s.pg) { $pgPid = " (started by this script, pid $($s.pg.Id))" }
    $qdPid = ''
    if ($null -ne $s.qd) { $qdPid = " (started by this script, pid $($s.qd.Id))" }
    Write-Host "postgres: $pgState on 127.0.0.1:$PgPort$pgPid"
    Write-Host "qdrant:   $qdState on 127.0.0.1:$QdrantPort$qdPid"
}

function Wait-ProcessGone($Entry, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($null -eq (Get-OurProcess $Entry)) { return $true }
        Start-Sleep -Milliseconds 300
    }
    return ($null -eq (Get-OurProcess $Entry))
}

function Stop-ByForce($Entry) {
    $p = Get-OurProcess $Entry
    if ($null -eq $p) { return }
    try { Stop-Process -Id $p.Id -Force -ErrorAction Stop } catch { }
}

# Stop one recorded service. Returns $true when it is gone.
function Stop-Postgres($Entry) {
    if ($null -eq (Get-OurProcess $Entry)) {
        Write-Host 'postgres: nothing of ours to stop'
        return $true
    }
    $r = Invoke-Native $PgCtl @('stop', '-D', $PgData, '-m', 'fast', '-w', '-t', '30')
    $note = ''
    if ($r.Code -ne 0) {
        $first = ($r.Output | Select-Object -First 1)
        $note = " (pg_ctl stop failed: $first)"
    }
    if (-not (Wait-ProcessGone $Entry 5)) {
        if ($r.Code -eq 0) { $note = ' (pg_ctl reported success but the process is still there)' }
        Stop-ByForce $Entry
        if (Wait-ProcessGone $Entry 10) {
            Write-Host "postgres: stopped by ending the process$note"
            return $true
        }
        Write-Host "postgres: STILL RUNNING, it could not be stopped$note"
        return $false
    }
    Write-Host "postgres: stopped$note"
    return $true
}

function Stop-Qdrant($Entry) {
    if ($null -eq (Get-OurProcess $Entry)) {
        Write-Host 'qdrant:   nothing of ours to stop'
        return $true
    }
    Stop-ByForce $Entry
    if (Wait-ProcessGone $Entry 10) {
        Write-Host 'qdrant:   stopped'
        return $true
    }
    Write-Host 'qdrant:   STILL RUNNING, it could not be stopped'
    return $false
}

function Stop-Services {
    $recorded = Read-Recorded
    $pgOk = $false
    $qdOk = $false
    try { $pgOk = Stop-Postgres $recorded.postgres } catch { Write-Host "postgres: could not be stopped: $_" }
    try { $qdOk = Stop-Qdrant $recorded.qdrant } catch { Write-Host "qdrant:   could not be stopped: $_" }
    # Keep the record of anything that is still running.
    $left = @{}
    if (-not $pgOk -and $null -ne $recorded.postgres) { $left['postgres'] = $recorded.postgres }
    if (-not $qdOk -and $null -ne $recorded.qdrant) { $left['qdrant'] = $recorded.qdrant }
    Write-Recorded $left
    if (-not ($pgOk -and $qdOk)) { exit 1 }
}

switch ($Action) {
    'start' { Start-Services }
    'stop' { Stop-Services }
    'status' { Show-Status }
}
