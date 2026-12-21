param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [int]$TimeoutSeconds = 90
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$AppPath = Join-Path $ProjectRoot "src\tradeguard\studio.py"

if (-not (Test-Path $AppPath)) {
    Write-Error "TradeGuard Studio source was not found: $AppPath"
    exit 1
}

$PythonLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
if (-not $PythonLauncher) {
    Write-Error "Python Launcher (py.exe) was not found. Install Python 3.10+ from python.org."
    exit 1
}

# Ask Windows for an available loopback port, then release it for Streamlit.
$Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$Listener.Start()
$Port = ([System.Net.IPEndPoint]$Listener.LocalEndpoint).Port
$Listener.Stop()

$Url = "http://127.0.0.1:$Port"
$Arguments = @(
    "-3", "-m", "streamlit", "run", "`"$AppPath`"",
    "--server.address", "127.0.0.1",
    "--server.port", "$Port",
    "--server.headless", "true",
    "--browser.gatherUsageStats", "false"
)

try {
    $Server = Start-Process -FilePath $PythonLauncher.Source -ArgumentList $Arguments -WorkingDirectory $ProjectRoot -WindowStyle Minimized -PassThru
} catch {
    Write-Error "Could not start TradeGuard Studio: $_"
    exit 1
}

$HealthUrl = "$Url/_stcore/health"
$Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$Ready = $false

while ((Get-Date) -lt $Deadline) {
    if ($Server.HasExited) {
        Write-Error "TradeGuard server exited before it became ready. Check the minimized TradeGuard server window."
        exit 1
    }
    try {
        $Response = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        if ($Response.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if (-not $Ready) {
    Write-Error "TradeGuard did not become ready within $TimeoutSeconds seconds. Check the minimized server window."
    exit 1
}

Start-Process $Url
Write-Host "TradeGuard Studio is ready at $Url"
exit 0
