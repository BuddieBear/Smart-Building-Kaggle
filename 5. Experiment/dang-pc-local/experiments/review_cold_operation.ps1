$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot
$am=Get-Content "$repo/results/nmindui-full30-6ef9f365/manifest.json" -Raw|ConvertFrom-Json
$bm=Get-Content "$repo/results/H-021-final20-revised/manifest.json" -Raw|ConvertFrom-Json
$out="$repo/results/cold-operation-20261207"
New-Item -ItemType Directory -Force $out|Out-Null
$buckets=@();$episodes=@();$daily=@()
foreach($name in @('building_train_1/fairbanks_1','building_train_2/fairbanks_2','building_train_8/fairbanks_8')) {
 foreach($arm in @('A','H-021')) {
  $folder=if($arm -eq 'A'){$am.records.$name.folder}else{$bm.sources.$name}
  $r=@(Import-Csv "$folder/$arm/reward_components.csv");$h=@(Import-Csv "$folder/$arm/ahu_log.csv")
  if($r.Count -ne 8640 -or $h.Count -ne 8640){throw 'length'}
  $cols=@($h[0].PSObject.Properties.Name|Where-Object {$_ -like 'ahu_run_cmds_*'})
  $groups=@{};$days=@{};$ep=$null
  for($i=0;$i -lt 8640;$i++) {
   $x=$r[$i];$dt=[datetime]::Parse($x.timestamp)
   if($dt -ne [datetime]::Parse($h[$i].timestamp)){throw 'time'}
   $on=0;foreach($col in $cols){$on += [int]$h[$i].$col}
   $occupied=[double]$x.total_occupancy -gt 0
   $gas=[double]$x.natural_gas_energy_cost;$elec=[double]$x.electricity_energy_cost
   $c=-0.6*[double]$x.normalized_productivity_regret;$e=0.2*[double]$x.normalized_energy_cost;$k=0.2*[double]$x.normalized_carbon_emission;$loss=-[double]$x.agent_reward
   if([math]::Abs($c+$e+$k-$loss) -gt 1e-7){throw 'reward'}
   $key=if($occupied){'occupied'}else{'vacant'};$key+=if($on){'_ahu_on'}else{'_ahu_off'}
   if(!$groups.ContainsKey($key)){$groups[$key]=[ordered]@{scenario=$name;arm=$arm;bucket=$key;steps=0;gas=0.0;electric=0.0;comfort=0.0;energy=0.0;carbon=0.0;loss=0.0}}
   $g=$groups[$key];$g.steps++;$g.gas+=$gas;$g.electric+=$elec;$g.comfort+=$c;$g.energy+=$e;$g.carbon+=$k;$g.loss+=$loss
   $day=$dt.ToString('yyyy-MM-dd')
   if(!$days.ContainsKey($day)){$days[$day]=[ordered]@{scenario=$name;arm=$arm;date=$day;first_ahu='';last_ahu='';first_occupied='';last_occupied='';gas=0.0;loss=0.0}}
   $d=$days[$day];$d.gas+=$gas;$d.loss+=$loss
   if($on){if(!$d.first_ahu){$d.first_ahu=$x.timestamp};$d.last_ahu=$x.timestamp}
   if($occupied){if(!$d.first_occupied){$d.first_occupied=$x.timestamp};$d.last_occupied=$x.timestamp}
   if($on -eq 0 -and $gas -gt 0){
    if($null -eq $ep){$ep=[ordered]@{scenario=$name;arm=$arm;start=$x.timestamp;end=$x.timestamp;steps=0;gas=0.0;loss=0.0;occupied_steps=0}}
    $ep.end=$x.timestamp;$ep.steps++;$ep.gas+=$gas;$ep.loss+=$loss;if($occupied){$ep.occupied_steps++}
   }elseif($null -ne $ep){$episodes += [pscustomobject]$ep;$ep=$null}
  }
  if($null -ne $ep){$episodes += [pscustomobject]$ep}
  foreach($g in $groups.Values){$buckets += [pscustomobject]$g}
  foreach($d in $days.Values){$daily += [pscustomobject]$d}
 }
}
$buckets|Export-Csv "$out/buckets.csv" -Encoding utf8
$episodes|Sort-Object {[double]$_.gas} -Descending|Export-Csv "$out/off-ahu-gas-episodes.csv" -Encoding utf8
$daily|Sort-Object scenario,arm,date|Export-Csv "$out/daily.csv" -Encoding utf8
$buckets|Sort-Object scenario,arm,bucket|Format-Table -AutoSize
$episodes|Sort-Object {[double]$_.gas} -Descending|Select-Object -First 8|ConvertTo-Json
