import csv
import json
import math
from pathlib import Path
from collections import defaultdict

BASE = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\outputs\ML-Competition\results\v2safe-full20-20261207-valid")
SIM = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")

AIR_WK = 1.2 * 1006.0
GAS_KWH_PER_KFT3 = 293.07107
GAS_CO2_PER_KFT3 = 53.12
GAS_CO2_KG_PER_KWH = GAS_CO2_PER_KFT3 / GAS_KWH_PER_KFT3
GAS_PRICE_BY_MONTH = [9.02, 8.35, 7.77, 7.26, 6.69, 6.86, 6.77, 6.76, 6.99, 7.19, 7.96, 8.98]

scenarios = [
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_8/fairbanks_8",
    "building_train_4/fairbanks_4",
    "building_train_1/denver_7",
    "building_train_2/denver_8",
    "building_train_1/phoenix_5",
    "building_train_8/atlanta_1",
]

for sc in scenarios:
    folder = BASE / sc.replace("/", "-")
    meta = json.loads((folder / "metadata.json").read_text())
    nz = len(meta["zones"])
    na = len(meta["ahus"])
    members = meta["members"]

    cfg_text = (SIM / "smart_buildings/training_scenarios" / sc / "config.gin").read_text()
    max_elec_w = max_gas_w = None
    for line in cfg_text.splitlines():
        if line.startswith("max_electricity_rate"):
            max_elec_w = float(line.split("=")[1].split("#")[0].strip())
        elif line.startswith("max_natural_gas_rate"):
            max_gas_w = float(line.split("=")[1].split("#")[0].strip())

    min_flow_per_ahu = [len(g) * 0.1 * 2.0 * math.sqrt(200.0 / 2000.0) for g in members]

    with (folder / "V2Safe/reward_components.csv").open() as f:
        rew_rows = list(csv.DictReader(f))
    with (folder / "V2Safe/ahu_log.csv").open() as f:
        ahu_rows = list(csv.DictReader(f))
    with (folder / "actions.jsonl").open() as f:
        act_lines = [json.loads(line) for line in f]

    n = len(rew_rows)
    sum_loss = sum_comf = sum_eng = sum_carb = 0.0
    sum_gas_usd = sum_elec_usd = sum_carb_kg = sum_gas_kwh = 0.0
    sum_oa_vent_w = sum_oa_vent_min_w = sum_ahu_cool_w = 0.0
    sum_flow_on = sum_min_flow_on = sum_excess_flow = 0.0
    ahu_on_steps = 0
    recirc_vals_on = []
    p_vals_on = []
    p_gt_205 = 0
    r_lt_69 = 0
    water_heating = []
    outside_list = []
    cool_while_gas_steps = 0

    # Extra diagnostics for cold
    by_tod = defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0, 0.0, 0.0]) # steps, loss, gas_w, ahu_on, flow, oa_vent_w, comf
    by_date = defaultdict(lambda: [0, 0.0, 0, 0.0, 0.0]) # occ_sum, loss, ahu_on, out_sum, gas_w
    # Track high pressure causing forced flow in satisfied zones
    forced_excess_min_flow_w = 0.0
    open_damper_excess_w = 0.0
    open_damper_steps = 0
    high_p_ahu_steps = 0
    low_recirc_oa_extra_w = 0.0
    unneeded_ahu_on_steps = 0 # AHU on while 0 valves > 0.01

    for idx in range(n):
        r = rew_rows[idx]
        a = ahu_rows[idx]
        act = act_lines[idx]
        cont = act["continuous"]

        loss = -float(r["agent_reward"])
        comf = -0.6 * float(r["normalized_productivity_regret"])
        eng = 0.2 * float(r["normalized_energy_cost"])
        carb = 0.2 * float(r["normalized_carbon_emission"])
        occ = float(r["total_occupancy"])
        e_usd = float(r["electricity_energy_cost"])
        g_usd = float(r["natural_gas_energy_cost"])
        c_kg = float(r["carbon_emitted"])

        sum_loss += loss
        sum_comf += comf
        sum_eng += eng
        sum_carb += carb
        sum_gas_usd += g_usd
        sum_elec_usd += e_usd
        sum_carb_kg += c_kg

        month = int(r["timestamp"][5:7])
        hour = int(r["timestamp"][11:13])
        date = r["timestamp"][:10]
        g_price = GAS_PRICE_BY_MONTH[month - 1] / GAS_KWH_PER_KFT3
        g_kwh = g_usd / g_price
        g_w = g_kwh * 12000.0
        sum_gas_kwh += g_kwh

        out_c = float(a["outside_air"]) - 273.15
        rec_c = float(a["recirculation_temp"]) - 273.15
        outside_list.append(out_c)

        water_c = 310.0 + 0.5 * (cont[3 * na] + 1.0) * 40.0 - 273.15
        dp_bar = 0.5 * (cont[3 * na + 1] + 1.0) * 20.0
        if dp_bar > 0.1:
            water_heating.append(water_c)

        dampers = [max(0.1, 0.5 * (cont[3 * na + 2 + 2 * z] + 1.0)) for z in range(nz)]
        valves = [0.5 * (cont[3 * na + 2 + 2 * z + 1] + 1.0) for z in range(nz)]

        step_oa_vent_w = 0.0
        step_oa_min_w = 0.0
        step_ahu_on = 0
        step_flow = 0.0
        step_cool_w = 0.0

        for i in range(na):
            run = 1 if float(a[f"ahu_run_cmds_{i}"]) > 0.5 else 0
            flow = float(a[f"ahu_flow_rates_{i}"])
            sup_c = float(a[f"ahu_supply_temps_{i}"]) - 273.15
            p_pa = 0.5 * (cont[3 * i + 1] + 1.0) * 2000.0
            r_frac = min(0.7, 0.5 * (cont[3 * i + 2] + 1.0))
            if run:
                ahu_on_steps += 1
                step_ahu_on += 1
                step_flow += flow
                sum_flow_on += flow
                sum_min_flow_on += min_flow_per_ahu[i]
                sum_excess_flow += max(0.0, flow - min_flow_per_ahu[i])
                recirc_vals_on.append(r_frac)
                p_vals_on.append(p_pa)
                if p_pa > 205.0:
                    p_gt_205 += 1
                    high_p_ahu_steps += 1
                if r_frac < 0.69:
                    r_lt_69 += 1
                dT_oa = max(0.0, rec_c - out_c)
                oa_w = flow * (1.0 - r_frac) * AIR_WK * dT_oa
                oa_min_w = min_flow_per_ahu[i] * 0.3 * AIR_WK * dT_oa
                step_oa_vent_w += oa_w
                step_oa_min_w += oa_min_w
                # Decompose oa_w above min_flow*0.3:
                # 1) extra OA due to r_frac < 0.7 at actual flow
                low_recirc_oa_extra_w += flow * max(0.0, 0.7 - r_frac) * AIR_WK * dT_oa
                # 2) extra flow at 0.3 OA due to pressure/damper:
                # flow when dampers at 0.1 and pressure p_pa:
                p_eff = max(200.0, p_pa)
                flow_at_min_damper_p = len(members[i]) * 0.1 * 2.0 * math.sqrt(p_eff / 2000.0)
                # wait: sum actual damper flows vs min_damper flow (if not capped by max_air_flow_rate=20)
                raw_sum_flow = sum(dampers[z] * 2.0 * math.sqrt(p_eff / 2000.0) for z in members[i])
                scale_cap = min(1.0, 20.0 / max(raw_sum_flow, 1e-9))
                # forced excess flow on zones whose valve is closed (<0.01) due to high P!
                for z in members[i]:
                    z_flow = dampers[z] * 2.0 * math.sqrt(p_eff / 2000.0) * scale_cap
                    z_min_flow = 0.1 * 2.0 * math.sqrt(200.0 / 2000.0)
                    if dampers[z] > 0.105:
                        open_damper_steps += 1
                        open_damper_excess_w += max(0.0, z_flow - 0.1 * 2.0 * math.sqrt(p_eff / 2000.0) * scale_cap) * 0.3 * AIR_WK * dT_oa
                    if p_eff > 205.0 and valves[z] < 0.01:
                        forced_excess_min_flow_w += max(0.0, 0.1 * 2.0 * math.sqrt(p_eff / 2000.0) * scale_cap - z_min_flow) * 0.3 * AIR_WK * dT_oa
                if all(valves[z] < 0.005 for z in members[i]):
                    unneeded_ahu_on_steps += 1

                mixed_c = r_frac * rec_c + (1.0 - r_frac) * out_c
                if mixed_c > sup_c + 0.05:
                    step_cool_w += flow * AIR_WK * (mixed_c - sup_c)

        sum_oa_vent_w += step_oa_vent_w
        sum_oa_vent_min_w += step_oa_min_w
        sum_ahu_cool_w += step_cool_w
        if step_cool_w > 100.0 and g_w > 100.0:
            cool_while_gas_steps += 1

        if hour < 6:
            tod = "00-06"
        elif hour == 6:
            tod = "06-07"
        elif hour < 19:
            tod = "07-19"
        else:
            tod = "19-24"
        b = by_tod[tod]
        b[0] += 1; b[1] += loss; b[2] += g_w; b[3] += step_ahu_on; b[4] += step_flow; b[5] += step_oa_vent_w; b[6] += comf

        d = by_date[date]
        d[0] += occ; d[1] += loss; d[2] += step_ahu_on; d[3] += out_c; d[4] += g_w

    mean_gas_w = sum_gas_kwh * 12000.0 / n
    print(f"=== {sc} (nz={nz}, na={na}, max_elec={max_elec_w/1e3:.0f}kW, max_gas={max_gas_w/1e3:.0f}kW) ===")
    print(f"  score={sum_loss/n:.6f} (sum={sum_loss:.2f}) | comf={sum_comf:.2f} ({100*sum_comf/sum_loss:.1f}%), eng={sum_eng:.2f} ({100*sum_eng/sum_loss:.1f}%), carb={sum_carb:.2f} ({100*sum_carb/sum_loss:.1f}%)")
    print(f"  outC: mean={sum(outside_list)/n:.2f}, min={min(outside_list):.2f}, max={max(outside_list):.2f}, <0C={100*sum(x<0 for x in outside_list)/n:.1f}%, <-20C={100*sum(x<-20 for x in outside_list)/n:.1f}%")
    print(f"  USD: gas=${sum_gas_usd:.2f}, elec=${sum_elec_usd:.2f} | gas_kWh={sum_gas_kwh:.0f} | carbon_kg={sum_carb_kg:.0f} (gas_CO2={sum_gas_kwh*GAS_CO2_KG_PER_KWH:.0f})")
    print(f"  AHU-steps ON: {ahu_on_steps}/{n*na} ({100*ahu_on_steps/(n*na):.1f}%) | avg flow ON={sum_flow_on/max(ahu_on_steps,1):.3f} vs min_floor={sum_min_flow_on/max(ahu_on_steps,1):.3f} m3/s (excess={100*sum_excess_flow/max(sum_flow_on,1e-9):.1f}%)")
    if ahu_on_steps:
        print(f"  When ON: recirc mean={sum(recirc_vals_on)/len(recirc_vals_on):.3f} (r<0.69: {100*r_lt_69/len(recirc_vals_on):.2f}%), P mean={sum(p_vals_on)/len(p_vals_on):.1f} Pa (P>205: {100*p_gt_205/len(p_vals_on):.1f}%)")
    print(f"  Mean gas W={mean_gas_w:.0f} W | OA_vent_actual={sum_oa_vent_w/n:.0f} W ({100*sum_oa_vent_w/(mean_gas_w*n):.1f}% of gas) | OA_vent_minfloor={sum_oa_vent_min_w/n:.0f} W ({100*sum_oa_vent_min_w/(mean_gas_w*n):.1f}% of gas)")
    print(f"  OA excess breakdown (avg W): low_recirc={low_recirc_oa_extra_w/n:.0f} W, open_damper={open_damper_excess_w/n:.0f} W, highP_on_no_reheat_zones={forced_excess_min_flow_w/n:.0f} W | cool_while_gas_steps={cool_while_gas_steps} | ahu_on_0_valves={unneeded_ahu_on_steps}")
    if "fairbanks" in sc:
        for tod in ["00-06", "06-07", "07-19", "19-24"]:
            b = by_tod[tod]
            print(f"    {tod}: loss%={100*b[1]/sum_loss:.1f}%, comf={b[6]:.2f}, gas%={100*b[2]/(mean_gas_w*n):.1f}%, ahu_on%={100*b[3]/(b[0]*na):.1f}%, flow_on={b[4]/max(b[3],1):.3f}, oa_vent%of_gas={100*b[5]/max(b[2],1e-9):.1f}%")
        emp = [(d, v[2], v[1], v[3]/288.0) for d, v in sorted(by_date.items()) if v[0] == 0 and v[2] > 0]
        print(f"    Empty days w/ AHU ON: {emp}")
