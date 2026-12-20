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
$DataDir = Join-Path $Local 'data'
$PgData = Join-Path $DataDir 'postgres'
$QdrantData = Join-Path $DataDir 'qdrant'
$LogDir = Join-Path $Local 'logs'
$PidFile = Join-Path $DataDir 'services.json'

$PgPort = 5433
$QdrantPort = 6333
$DbName = 'assistant'
$DbUser = 'assistant'
$DbPassword = 'assistant'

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

function Read-Recorded {
    if (Test-Path $PidFile) {
        return (Get-Content $PidFile -Raw | ConvertFrom-Json)
    }
    return $null
}

# A recorded process counts only if the id AND the start time still match.
function Get-OurProcess($Entry) {
    if ($null -eq $Entry) { return $null }
    $p = Get-Process -Id $Entry.pid -ErrorAction SilentlyContinue
    if ($null -eq $p) { return $null }
    if ($p.StartTime.ToUniversalTime().ToString('o') -ne $Entry.started) { return $null }
    return $p
}

function Save-Recorded([string]$Name, $Process) {
    $data = @{}
    $old = Read-Recorded
    if ($null -ne $old) {
        foreach ($prop in $old.PSObject.Properties) { $data[$prop.Name] = $prop.Value }
    }
    $data[$Name] = @{ pid = $Process.Id; started = $Process.StartTime.ToUniversalTime().ToString('o') }
    New-Item -ItemType Directory -Force $DataDir | Out-Null
    $data | ConvertTo-Json -Depth 4 | Set-Content -Path $PidFile -Encoding ASCII
}

function Test-PostgresReady {
    & (Join-Path $PgBin 'pg_isready.exe') -h 127.0.0.1 -p $PgPort 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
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

function Wait-Until([scriptblock]$Check, [string]$Name, [string]$LogFile, [int]$Seconds = 60) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if (& $Check) { return }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "ERROR: $Name did not answer within $Seconds seconds. See the log: $LogFile"
    exit 1
}

function Initialize-Postgres {
    if (Test-Path (Join-Path $PgData 'PG_VERSION')) { return }
    New-Item -ItemType Directory -Force $PgData | Out-Null
    $pwFile = Join-Path $DataDir 'pg_password.tmp'
    Set-Content -Path $pwFile -Value $DbPassword -Encoding ASCII
    try {
        & (Join-Path $PgBin 'initdb.exe') -D $PgData -U $DbUser -E UTF8 --locale=C --auth=scram-sha-256 "--pwfile=$pwFile" | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'ERROR: initdb failed. Delete .local\data\postgres and try again.'
            exit 1
        }
    }
    finally {
        Remove-Item $pwFile -Force -ErrorAction SilentlyContinue
    }
}

function New-DatabaseIfMissing {
    $env:PGPASSWORD = $DbPassword
    try {
        $psql = Join-Path $PgBin 'psql.exe'
        $exists = & $psql -h 127.0.0.1 -p $PgPort -U $DbUser -d postgres -tA -c "SELECT 1 FROM pg_database WHERE datname = '$DbName'"
        if ("$exists".Trim() -ne '1') {
            & (Join-Path $PgBin 'createdb.exe') -h 127.0.0.1 -p $PgPort -U $DbUser $DbName
            if ($LASTEXITCODE -ne 0) {
                Write-Host "ERROR: could not create the $DbName database."
                exit 1
            }
        }
    }
    finally {
        Remove-Item Env:\PGPASSWORD -ErrorAction SilentlyContinue
    }
}

function Start-Services {
    Show-MissingDownloads
    New-Item -ItemType Directory -Force $DataDir, $QdrantData, $LogDir | Out-Null
    $recorded = Read-Recorded

    # Postgres
    $pg = Get-OurProcess $recorded.postgres
    if ($null -eq $pg) {
        if (Test-PortInUse $PgPort) {
            Write-Host "ERROR: port $PgPort is already used by another program. Stop it or free the port, then run start again. Nothing was changed."
            exit 1
        }
    }
    # Qdrant
    $qd = Get-OurProcess $recorded.qdrant
    if ($null -eq $qd) {
        if (Test-PortInUse $QdrantPort) {
            Write-Host "ERROR: port $QdrantPort is already used by another program. Stop it or free the port, then run start again. Nothing was changed."
            exit 1
        }
    }

    if ($null -eq $pg) {
        Initialize-Postgres
        $pgLog = Join-Path $LogDir 'postgres.log'
        $pgArgs = @('-D', "`"$PgData`"", '-p', "$PgPort", '-c', 'listen_addresses=127.0.0.1')
        $pgProc = Start-Process -FilePath (Join-Path $PgBin 'postgres.exe') -ArgumentList $pgArgs `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $LogDir 'postgres.out.log') `
            -RedirectStandardError $pgLog
        Save-Recorded 'postgres' $pgProc
    }
    if ($null -eq $qd) {
        $env:QDRANT__SERVICE__HOST = '127.0.0.1'
        $env:QDRANT__SERVICE__HTTP_PORT = "$QdrantPort"
        $env:QDRANT__SERVICE__GRPC_PORT = '6334'
        $env:QDRANT__STORAGE__STORAGE_PATH = $QdrantData
        $env:QDRANT__STORAGE__SNAPSHOTS_PATH = (Join-Path $QdrantData 'snapshots')
        $env:QDRANT__TELEMETRY_DISABLED = 'true'
        $qdLog = Join-Path $LogDir 'qdrant.log'
        $qdProc = Start-Process -FilePath $QdrantExe -WorkingDirectory $Local `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput $qdLog `
            -RedirectStandardError (Join-Path $LogDir 'qdrant.err.log')
        Save-Recorded 'qdrant' $qdProc
    }

    Wait-Until { Test-PostgresReady } 'Postgres' (Join-Path $LogDir 'postgres.log')
    New-DatabaseIfMissing
    Wait-Until { Test-QdrantReady } 'Qdrant' (Join-Path $LogDir 'qdrant.log')
    Show-Status
}

function Show-Status {
    $recorded = Read-Recorded
    $pgState = 'stopped'
    if (Test-PostgresReady) { $pgState = 'running' }
    $qdState = 'stopped'
    if (Test-QdrantReady) { $qdState = 'running' }
    $pgPid = ''
    if ($null -ne (Get-OurProcess $recorded.postgres)) { $pgPid = " (started by this script, pid $($recorded.postgres.pid))" }
    $qdPid = ''
    if ($null -ne (Get-OurProcess $recorded.qdrant)) { $qdPid = " (started by this script, pid $($recorded.qdrant.pid))" }
    Write-Host "postgres: $pgState on 127.0.0.1:$PgPort$pgPid"
    Write-Host "qdrant:   $qdState on 127.0.0.1:$QdrantPort$qdPid"
}

function Stop-Services {
    $recorded = Read-Recorded
    $pg = Get-OurProcess $recorded.postgres
    if ($null -ne $pg) {
        # Ask Postgres to shut down cleanly, then make sure the process is gone.
        & (Join-Path $PgBin 'pg_ctl.exe') stop -D $PgData -m fast 2>&1 | Out-Null
        if ($null -ne (Get-OurProcess $recorded.postgres)) { Stop-Process -Id $pg.Id -Force }
        Write-Host 'postgres: stopped'
    }
    else {
        Write-Host 'postgres: nothing of ours to stop'
    }
    $qd = Get-OurProcess $recorded.qdrant
    if ($null -ne $qd) {
        Stop-Process -Id $qd.Id -Force
        Write-Host 'qdrant:   stopped'
    }
    else {
        Write-Host 'qdrant:   nothing of ours to stop'
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

switch ($Action) {
    'start' { Start-Services }
    'stop' { Stop-Services }
    'status' { Show-Status }
}
