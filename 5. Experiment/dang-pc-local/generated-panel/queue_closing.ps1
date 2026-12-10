param([string]$Python, [string]$Runner, [string]$Output, [switch]$Singapore)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $Output | Out-Null

function Run-Pairs([string[]]$Cases) {
    $jobs = foreach ($case in $Cases) {
        foreach ($arm in 'A','B') {
            $dir = Join-Path $Output "$case-$arm"
            Start-Process -FilePath $Python -ArgumentList "`"$Runner`" $case $arm --output `"$dir`"" -WindowStyle Hidden -PassThru -RedirectStandardOutput "$dir.out" -RedirectStandardError "$dir.err"
        }
    }
    $jobs | Wait-Process -ErrorAction SilentlyContinue
    foreach ($case in $Cases) {
        $a = Get-Content (Join-Path $Output "$case-A/audit.json") -Raw | ConvertFrom-Json
        $b = Get-Content (Join-Path $Output "$case-B/audit.json") -Raw | ConvertFrom-Json
        if ($a.num_steps -ne 8640 -or $b.num_steps -ne 8640 -or $a.manifest.config_sha256 -ne $b.manifest.config_sha256) {
            throw "Invalid pair: $case"
        }
        $tsA = @(Import-Csv (Join-Path $Output "$case-A/RecoveryFloor/timeseries.csv"))
        $tsB = @(Import-Csv (Join-Path $Output "$case-B/RecoveryFloor/timeseries.csv"))
        if ($tsA.Count -ne 8640 -or $tsB.Count -ne 8640) { throw "Incomplete trace: $case" }
        $fields = @($tsA[0].PSObject.Properties.Name | Where-Object { $_ -match 'timestamp|occupancy' })
        if ($fields.Count -lt 2) { throw "Missing occupancy or timestamp: $case" }
        for ($i=0; $i -lt 8640; $i++) {
            foreach ($field in $fields) {
                if ($tsA[$i].$field -ne $tsB[$i].$field) { throw "Trace mismatch: $case at $i" }
            }
        }
        [pscustomobject]@{case=$case; original=-$a.mean_reward; closing=-$b.mean_reward;
                          delta_pct=100*($b.mean_reward/$a.mean_reward-1);
                          seconds_original=$a.wall_seconds; seconds_closing=$b.wall_seconds}
    }
}

try {
    if ($Singapore) {
        $pairs = @(Run-Pairs @('singapore1','singapore7'))
        $delta = 100*(($pairs.closing | Measure-Object -Average).Average / ($pairs.original | Measure-Object -Average).Average - 1)
        @{pairs=$pairs; mean_delta_pct=$delta; status='complete'} | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Output 'singapore.json')
        exit 0
    }
    $first = @(Run-Pairs @('atlanta8','singapore4'))
    $delta = 100*(($first.closing | Measure-Object -Average).Average / ($first.original | Measure-Object -Average).Average - 1)
    $status = if ($delta -lt 0) {'phoenix_started'} else {'stopped'}
    @{pairs=$first; mean_delta_pct=$delta; status=$status} | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Output 'stage1.json')
    if ($delta -lt 0) {
        $second = @(Run-Pairs @('phoenix5','phoenix6'))
        @{pairs=$second; status='complete'} | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Output 'stage2.json')
    }
} catch {
    $_ | Out-String | Set-Content (Join-Path $Output 'queue-error.txt')
    throw
}
