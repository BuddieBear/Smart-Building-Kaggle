# Observed airport weather for the Smart Buildings simulator

Four airports supply 35,020 usable routine METAR reports from January through December 2023. Each city has one annual replay CSV and two presets pointing into it. Winter starts January 15 and summer starts July 15, both at 06:00 on the simulator clock. The same dates make it possible to compare buildings under different cities' weather.

| City | Airport station | Usable reports | Longest interval between reports |
| --- | --- | ---: | ---: |
| Seattle | KSEA, Seattle–Tacoma | 8,753 | 3 hours |
| Miami | KMIA, Miami International | 8,757 | 2 hours |
| Boston | KBOS, Logan | 8,757 | 2 hours |
| Albuquerque | KABQ, International Sunport | 8,753 | 5 hours |

## Files and provenance

- `raw/` contains the original downloads from the [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml).
- `csv/` contains the simulator fields `Time` (UTC), `TempF` (degrees Fahrenheit), and `Humidity` (relative humidity in percent). These preserve the original report times and values. Six reports with missing fields were omitted. The simulator interpolates between retained reports. The longest gap runs from July 24 at 16:52 to 21:52 UTC in Albuquerque, inside its summer preset.
- `presets/` contains eight simulator YAML files. Each uses the replay controller's default air convection coefficient of 12 W/m²/K as a fixed modeling assumption for all four cities.
- [manifest.json](manifest.json) lists each download URL, file checksum, first and last timestamps, and every interval longer than 90 minutes. Running `python prepare.py` in this directory rebuilds the replay files, presets and manifest from the raw downloads.

## Use a preset

From the Kaggle workspace root in PowerShell, this example pairs the Seattle winter preset with the kit's first training building. On Windows the final command converts generated Gin file paths to forward slashes before the simulator reads them.

```powershell
$preset = (Resolve-Path '6. Data/observed_weather_2023/presets/seattle_winter.yaml').Path
Push-Location '2. Simulator kit/starter-kit-main'
.\.venv\Scripts\python.exe smart_buildings/run_scenario_generator.py --buildings building_train_1 --weathers "$preset" --output-dir observed_weather_cases
Get-ChildItem 'observed_weather_cases/building_train_1/seattle_winter' -Filter config.gin | ForEach-Object {
    $config = [IO.File]::ReadAllText($_.FullName).Replace('\', '/')
    [IO.File]::WriteAllText($_.FullName, $config)
}
Pop-Location
```

All eight presets were paired with the kit's first training building. The replay controller returned temperature and humidity at every five-minute interval for the first 30 days of each preset. One original station report per preset was also checked against the replay values.
