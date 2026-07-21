param(
    [string]$SshHost = "root@192.168.0.211"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = (Get-Command python).Source
$LocalLogRoot = Join-Path $env:LOCALAPPDATA "SBeA\transfer_logs"
New-Item -ItemType Directory -Path $LocalLogRoot -Force | Out-Null
$Stdout = Join-Path $LocalLogRoot "official_full_20260718.stdout.log"
$Stderr = Join-Path $LocalLogRoot "official_full_20260718.stderr.log"

# 参数使用数组传给 Start-Process，避免 URL、MD5 或远端路径被 PowerShell 二次解释。
$Arguments = @(
    "-m", "sbea_linux.data_tools.http_to_ssh",
    "--url", "https://ndownloader.figshare.com/files/39698587",
    "--ssh-host", $SshHost,
    "--remote-part", "/mnt/nas/rat_analyze/SBeA/data/official_full/archive/SBeA_upload_data.zip.part",
    "--remote-final", "/mnt/nas/rat_analyze/SBeA/data/official_full/archive/SBeA_upload_data.zip",
    "--expected-size", "17499141394",
    "--expected-md5", "3b753b4a00accf596b349bbc9d4b3a44",
    "--remote-log", "/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.log",
    "--remote-pid", "/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.pid",
    "--remote-status", "/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.status",
    "--chunk-mib", "8",
    "--progress-mib", "256"
)

# 后台窗口必须隐藏；真实进度、PID和状态由下载器同步写入NAS。
$Process = Start-Process `
    -FilePath $Python `
    -ArgumentList $Arguments `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -PassThru

[PSCustomObject]@{
    ControllerPid = $Process.Id
    HasExited = $Process.HasExited
    LocalStdout = $Stdout
    LocalStderr = $Stderr
    RemoteLog = "/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.log"
    RemoteStatus = "/mnt/nas/rat_analyze/SBeA/logs/download_official_full_20260718.status"
} | ConvertTo-Json
