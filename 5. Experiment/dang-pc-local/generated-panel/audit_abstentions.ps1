param([Parameter(Mandatory)][string]$Run)
$ErrorActionPreference = 'Stop'
$events = foreach ($dir in Get-ChildItem -LiteralPath $Run -Directory) {
    $rows = @(Get-Content (Join-Path $dir.FullName 'trace.jsonl') | ForEach-Object { ConvertFrom-Json $_ })
    $check = Get-Content (Join-Path $dir.FullName 'noise_comparison.json') -Raw | ConvertFrom-Json
    $caseEvents = @(for ($i = 6; $i -lt $rows.Count-6; $i++) {
        $row = $rows[$i]
        if ($null -eq $row.residual -or $row.change -ne -1 -or ($row.credits_delta | Where-Object { $_ -gt 0 })) { continue }
        $actual = $i + $check.lag
        $target = -1
        $moved = 0
        for ($j = 0; $j -lt $row.occupancy.Count; $j++) {
            $change = $rows[$actual].occupancy[$j] - $rows[$actual-1].occupancy[$j]
            $moved += [math]::Abs($change)
            if ($change -eq -1) { $target = $j }
        }
        if ($moved -ne 1 -or $target -lt 0) { continue }
        $empty = $rows[$actual].occupancy[$target] -eq 0
        $end = $actual
        if ($empty) {
            while ($end -lt $rows.Count -and $rows[$end].occupancy[$target] -eq 0) { $end++ }
        }
        $release = $null
        if ($empty) {
            for ($k = $i; $k -lt $end; $k++) {
                if ($rows[$k].released_after[$target]) { $release = $k + 1; break }
            }
        }
        [pscustomobject]@{
            case = $dir.Name; controller_step = $i+1; occupancy_step = $actual+1
            room_index = $target; remaining_people = $rows[$actual].occupancy[$target]
            empty_minutes = ($end-$actual)*5
            right_censored = $empty -and $end -eq $rows.Count
            already_released = [bool]$row.released_before[$target]
            first_release_step_before_return = $release
        }
    })
    if ($caseEvents.Count -ne $check.actual_abstain) { throw "Count mismatch: $($dir.Name)" }
    $caseEvents
}
$events | Export-Csv (Join-Path $Run 'abstentions.csv') -NoTypeInformation
$events | Group-Object case | ForEach-Object {
    $vacant = @($_.Group | Where-Object remaining_people -eq 0)
    $durations = @($vacant.empty_minutes | Sort-Object)
    [pscustomobject]@{
        case=$_.Name; total=$_.Count; empty=$vacant.Count
        already=@($vacant | Where-Object already_released).Count
        later=@($vacant | Where-Object { -not $_.already_released -and $null -ne $_.first_release_step_before_return }).Count
        no_release=@($vacant | Where-Object { -not $_.already_released -and $null -eq $_.first_release_step_before_return }).Count
        minutes=($durations -join ',')
        censored=@($vacant | Where-Object right_censored).Count
    }
} | ConvertTo-Json
$events | Where-Object { $_.remaining_people -eq 0 -and -not $_.already_released -and $null -eq $_.first_release_step_before_return } | Sort-Object empty_minutes -Descending | Select-Object -First 4 | ConvertTo-Json
