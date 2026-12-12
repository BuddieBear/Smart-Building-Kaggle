"""Rebuild the simulator inputs from the archived IEM downloads, offline."""

import csv
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KIT_WEATHER = ROOT.parents[1] / "2. Simulator kit/starter-kit-main/smart_buildings/weather"
STATIONS = {
    "SEA": ("seattle", "Seattle-Tacoma International"),
    "MIA": ("miami", "Miami International"),
    "BOS": ("boston", "Boston Logan International"),
    "ABQ": ("albuquerque", "Albuquerque International Sunport"),
}
STARTS = {"winter": "2023-01-15 06:00", "summer": "2023-07-15 06:00"}


def prepare(station, city, airport):
    raw = ROOT / "raw" / f"{station}.csv"
    cleaned = ROOT / "csv" / f"{city}.csv"
    with raw.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    observations = {}
    missing = 0
    for row in rows:
        time = datetime.fromisoformat(row["valid"])
        if time.year != 2023 or row["station"] != station:
            raise ValueError(f"Unexpected year or station in {raw} at {time}")
        values = row["tmpf"], row["relh"]
        if "M" in values or "" in values:
            missing += 1
            continue
        if not math.isfinite(float(values[0])) or not 0 <= float(values[1]) <= 100:
            raise ValueError(f"Invalid reading in {raw} at {time}")
        if time in observations and observations[time] != values:
            raise ValueError(f"Conflicting readings in {raw} at {time}")
        observations[time] = values

    times = sorted(observations)
    with cleaned.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Time", "TempF", "Humidity"))
        writer.writerows((time.isoformat(sep=" "), *observations[time]) for time in times)

    presets = {}
    weather_path = Path(os.path.relpath(cleaned, KIT_WEATHER)).as_posix()
    for season, start in STARTS.items():
        name = f"{city}_{season}"
        preset = ROOT / "presets" / f"{name}.yaml"
        preset.write_text(
            f"name: {name}\nweather_csv: '{weather_path}'\n"
            f"convection_coefficient: 12.0\nstart_timestamp: '{start}'\n",
            encoding="utf-8",
        )
        presets[season] = {"file": preset.relative_to(ROOT).as_posix(), "start": start}

    gaps = [
        {"from_utc": str(a), "to_utc": str(b), "minutes": int((b-a).total_seconds() / 60)}
        for a, b in zip(times, times[1:]) if (b-a).total_seconds() > 90 * 60
    ]
    return {
        "station": station, "airport": airport,
        "archive_url": (
            f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={station}"
            "&data=tmpf&data=relh&year1=2023&month1=1&day1=1&year2=2024&month2=1&day2=1"
            "&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
        ),
        "raw_file": raw.relative_to(ROOT).as_posix(),
        "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "replay_file": cleaned.relative_to(ROOT).as_posix(),
        "replay_sha256": hashlib.sha256(cleaned.read_bytes()).hexdigest(),
        "raw_reports": len(rows), "missing_reports_skipped": missing,
        "identical_duplicates_skipped": len(rows) - missing - len(times),
        "replay_observations": len(times),
        "first_utc": str(times[0]), "last_utc": str(times[-1]),
        "intervals_over_90_minutes": gaps, "presets": presets,
    }


if __name__ == "__main__":
    for folder in ("csv", "presets"):
        (ROOT / folder).mkdir(exist_ok=True)
    manifest = {city: prepare(station, city, airport) for station, (city, airport) in STATIONS.items()}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
