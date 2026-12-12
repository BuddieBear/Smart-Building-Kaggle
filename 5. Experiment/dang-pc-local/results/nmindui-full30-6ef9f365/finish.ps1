param([Parameter(Mandatory)][int]$SchedulerPid)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '../..')).Path
$runner = Join-Path $repo 'experiments/scan_nmindui_full.py'
$python = Join-Path $env:USERPROFILE 'AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe'
$process = Get-Process -Id $SchedulerPid -ErrorAction SilentlyContinue
if ($process) { $process.WaitForExit() }
if (!(Test-Path "$root/manifest.json")) {
    & $python -u $runner $root
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$m = Get-Content "$root/manifest.json" -Raw | ConvertFrom-Json
$rows = Import-Csv "$root/scores.csv"
$mean = $rows | Where-Object scenario -eq 'MEAN'
if ($rows.Count -ne 31 -or @($m.records.PSObject.Properties).Count -ne 30 -or $m.steps -ne 8640 -or !$mean) {
    throw 'Manifest or scores incomplete'
}
$matches = @($rows | Where-Object prefix_1440_matches -eq 'True').Count
$folder = Split-Path $root -Leaf
$heading = '## nmindui · Baseline 30 ca × 8.640 bước'
$research = Join-Path $repo 'research.md'
if (!(Select-String -LiteralPath $research -SimpleMatch $heading -Quiet)) {
    $seconds = [math]::Round($m.elapsed, 2)
    $score = '{0:F10}' -f [double]$mean.score
    @"

$heading

Đã xác minh đủ 30/30 ca A, mỗi ca 8.640 bước với reward hữu hạn. Score trung bình $score, thời gian hàng đợi tích lũy $seconds giây. Chạy trên PC tối đa 4 job vì laptop từ chối SSH. Seed 42, simulator 1fb7560, hash policy và config khớp. Có $matches/30 tiền tố 1.440 bước khớp từng dòng với log trước. Dùng lại runner A, bỏ hook log ngắn làm gián đoạn fallback gốc và ghi riêng các lỗi fallback trong audit. Không dùng lại log 1.440 bước như kết quả hoàn tất. [Score](results/$folder/scores.csv) · [Manifest và log](results/$folder/manifest.json).
"@ | Add-Content -LiteralPath $research -Encoding utf8
}
"VERIFIED 30/30; mean=$($mean.score); seconds=$($m.elapsed); prefix_matches=$matches"
