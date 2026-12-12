$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot
$am=Get-Content "$repo/results/nmindui-full30-6ef9f365/manifest.json" -Raw|ConvertFrom-Json
$bm=Get-Content "$repo/results/H-021-final20-revised/manifest.json" -Raw|ConvertFrom-Json
$out="$repo/results/cold-review-20261207"
New-Item -ItemType Directory -Force $out|Out-Null
$all=@();$events=@()
foreach($name in @('building_train_1/fairbanks_1','building_train_2/fairbanks_2','building_train_8/fairbanks_8')) {
 foreach($arm in @('A','H-021')) {
  $folder=if($arm -eq 'A'){$am.records.$name.folder}else{$bm.sources.$name}
  $r=@(Import-Csv "$folder/$arm/reward_components.csv")
  $t=@(Import-Csv "$folder/$arm/timeseries.csv")
  if($r.Count -ne 8640 -or $t.Count -ne 8640){throw 'length'}
  $first=@{};$groups=@{}
  $zones=@($t[0].PSObject.Properties.Name|Where-Object {$_ -like 'zone_*'})
  for($i=0;$i -lt $r.Count;$i++) {
   $x=$r[$i];if($x.timestamp -ne $t[$i].timestamp){throw 'timestamp'}
   $dt=[datetime]::Parse($x.timestamp);$day=$dt.ToString('yyyy-MM-dd');$occ=[double]$x.total_occupancy -gt 0
   if($occ -and !$first.ContainsKey($day)){$first[$day]=$dt}
   $period=if(!$occ){'vacant'}elseif(($dt-$first[$day]).TotalMinutes -lt 60){'first_hour'}else{'later'}
   $c=-0.6*[double]$x.normalized_productivity_regret;$e=0.2*[double]$x.normalized_energy_cost;$k=0.2*[double]$x.normalized_carbon_emission;$loss=-[double]$x.agent_reward
   if([math]::Abs($c+$e+$k-$loss) -gt 1e-7){throw 'weights'}
   if(!$groups.ContainsKey($period)){$groups[$period]=[ordered]@{scenario=$name;arm=$arm;period=$period;steps=0;comfort=0.0;energy=0.0;carbon=0.0;loss=0.0;gas_cost=0.0;electric_cost=0.0}}
   $g=$groups[$period];$g.steps++;$g.comfort+=$c;$g.energy+=$e;$g.carbon+=$k;$g.loss+=$loss;$g.gas_cost += [double]$x.natural_gas_energy_cost;$g.electric_cost += [double]$x.electricity_energy_cost
   if($occ){
    $min=1000.0;$max=0.0
    foreach($z in $zones){$v=[double]$t[$i].$z;if($v -lt $min){$min=$v};if($v -gt $max){$max=$v}}
    if([math]::Max(294-$min,$max-297) -gt 5){$events += [pscustomobject]@{scenario=$name;arm=$arm;timestamp=$x.timestamp;comfort_raw=-[double]$x.normalized_productivity_regret;comfort=$c;energy=$e;carbon=$k;loss=$loss;min_k=$min;max_k=$max}}
   }
  }
  foreach($g in $groups.Values){$all += [pscustomobject]$g}
 }
}
$all|Sort-Object scenario,arm,period|Export-Csv "$out/periods.csv" -Encoding utf8
$events|Export-Csv "$out/deep-events.csv" -Encoding utf8
$all|ConvertTo-Json|Set-Content "$out/periods.json" -Encoding utf8
$all|Format-Table scenario,arm,period,steps,comfort,energy,carbon,loss,gas_cost,electric_cost -AutoSize
$events|Group-Object scenario,arm|ForEach-Object {[pscustomobject]@{case=$_.Name;steps=$_.Count;comfort=($_.Group|Measure-Object comfort -Sum).Sum;loss=($_.Group|Measure-Object loss -Sum).Sum}}|Format-Table -AutoSize
