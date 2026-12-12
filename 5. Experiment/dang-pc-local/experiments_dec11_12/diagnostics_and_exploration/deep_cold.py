import csv
import json
import math
from pathlib import Path
from collections import defaultdict

BASE = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\outputs\ML-Competition\results\v2safe-full20-20261207-valid")
SIM = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
MANIFEST = json.loads((BASE / "manifest.json").read_text())

AIR_WK = 1.2 * 1006.0
GAS_KWH_PER_KFT3 = 293.07107
GAS_PRICE_BY_MONTH = [9.02, 8.35, 7.77, 7.26, 6.69, 6.86, 6.77, 6.76, 6.99, 7.19, 7.96, 8.98]

for sc in ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2", "building_train_8/fairbanks_8"]:
    folder = BASE / sc.replace("/", "-")
    meta = json.loads((folder / "metadata.json").read_text())
    nz = len(meta["zones"])
    na = len(meta["ahus"])
    members = meta["members"]
    min_flow_per_ahu = [len(g) * 0.1 * 2.0 * math.sqrt(200.0 / 2000.0) for g in members]

    with (folder / "V2Safe/reward_components.csv").open() as f:
        rew = list(csv.DictReader(f))
    with (folder / "V2Safe/ahu_log.csv").open() as f:
        ahu = list(csv.DictReader(f))
    with (folder / "V2Safe/timeseries.csv").open() as f:
        ts = list(csv.DictReader(f))
    with (folder / "actions.jsonl").open() as f:
        acts = [json.loads(line) for line in f]

    nmi_folder = Path(MANIFEST["baseline"][sc]["folder"])
    nmi_rew = list(csv.DictReader((nmi_folder / "A/reward_components.csv").open()))
    nmi_ahu = list(csv.DictReader((nmi_folder / "A/ahu_log.csv").open()))

    n = len(rew)
    print(f"================ {sc} (nz={nz}, na={na}) ================")
    tod_cmp = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for i in range(n):
        h = int(rew[i]["timestamp"][11:13])
        tod = "00-06" if h < 6 else ("06-07" if h == 6 else ("07-19" if h < 19 else "19-24"))
        v2_l = -float(rew[i]["agent_reward"])
        nm_l = -float(nmi_rew[i]["agent_reward"])
        v2_c = -0.6 * float(rew[i]["normalized_productivity_regret"])
        nm_c = -0.6 * float(nmi_rew[i]["normalized_productivity_regret"])
        v2_g = float(rew[i]["natural_gas_energy_cost"])
        nm_g = float(nmi_rew[i]["natural_gas_energy_cost"])
        x = tod_cmp[tod]
        x[0] += v2_l; x[1] += nm_l; x[2] += v2_c; x[3] += nm_c; x[4] += v2_g; x[5] += nm_g
    print("  TOD comparison (V2Safe_CleanDrift vs nmindui A):")
    for tod in ["00-06", "06-07", "07-19", "19-24"]:
        x = tod_cmp[tod]
        diff = x[0] - x[1]
        print(f"    {tod}: V2={x[0]:.2f} vs NMI={x[1]:.2f} (diff={diff:+.2f}) | comf {x[2]:.2f} vs {x[3]:.2f} | gas$ {x[4]:.1f} vs {x[5]:.1f}")

    v2_ahu_on = sum(1 for a in ahu for j in range(na) if float(a[f"ahu_run_cmds_{j}"]) > 0.5)
    nm_ahu_on = sum(1 for a in nmi_ahu for j in range(na) if float(a[f"ahu_run_cmds_{j}"]) > 0.5)
    v2_flow_sum = sum(float(a[f"ahu_flow_rates_{j}"]) for a in ahu for j in range(na))
    nm_flow_sum = sum(float(a[f"ahu_flow_rates_{j}"]) for a in nmi_ahu for j in range(na))
    print(f"  AHU-steps ON: V2={v2_ahu_on} vs NMI={nm_ahu_on} | Total flow-sum: V2={v2_flow_sum:.1f} vs NMI={nm_flow_sum:.1f}")

    water_list = []
    dp_list = []
    preheat_start_hours = []
    day_prev_on = False
    open_dampers_count_when_on = []
    water_under_340_while_dp_gt_12 = 0
    water_under_340_while_comf_loss = 0
    comf_loss_steps = 0
    occ_released_zone_steps = 0
    occ_unrel_above_21_zone_steps = 0
    occ_total_zone_steps = 0
    # Also check: during 00-06 preheat, how many steps have ANY AHU ON, and what is flow/gas per hour (00,01,02,03,04,05)?
    preheat_by_hr = defaultdict(lambda: [0, 0.0, 0.0, 0.0]) # ahu_on_steps, loss, gas_w, flow
    # Check: during 07-19, how many AHU steps have >0 released zones, and how much gas/flow happens in AHUs where some/most zones are >= low?
    ahu_on_few_cold = [0, 0, 0] # total_on, <=2 zones valve>0, <=1 zone valve>0

    for i in range(n):
        r = rew[i]
        a = ahu[i]
        act = acts[i]
        cont = act["continuous"]
        dbg = act["debug"]
        est, low, high, reading = dbg
        water_k = 310.0 + 0.5 * (cont[3 * na] + 1.0) * 40.0
        dp_bar = 0.5 * (cont[3 * na + 1] + 1.0) * 20.0
        dampers = [max(0.1, 0.5 * (cont[3 * na + 2 + 2 * z] + 1.0)) for z in range(nz)]
        valves = [0.5 * (cont[3 * na + 2 + 2 * z + 1] + 1.0) for z in range(nz)]
        occ = float(r["total_occupancy"])
        comf_l = -0.6 * float(r["normalized_productivity_regret"])
        loss = -float(r["agent_reward"])
        month = int(r["timestamp"][5:7])
        g_price = GAS_PRICE_BY_MONTH[month - 1] / GAS_KWH_PER_KFT3
        g_w = float(r["natural_gas_energy_cost"]) / g_price * 12000.0
        h = int(r["timestamp"][11:13])

        if dp_bar > 0.1:
            water_list.append(water_k)
            dp_list.append(dp_bar)
        if dp_bar >= 12.0 and water_k < 340.0:
            water_under_340_while_dp_gt_12 += 1
        if comf_l > 1e-6:
            comf_loss_steps += 1
            if water_k < 340.0:
                water_under_340_while_comf_loss += 1

        any_on = any(float(a[f"ahu_run_cmds_{j}"]) > 0.5 for j in range(na))
        if h < 6 and any_on and not day_prev_on:
            preheat_start_hours.append((r["timestamp"], min(est) - 273.15, sum(est)/len(est) - 273.15, float(a["outside_air"]) - 273.15))
        day_prev_on = any_on

        if h < 6:
            on_cnt = sum(1 for j in range(na) if float(a[f"ahu_run_cmds_{j}"]) > 0.5)
            fl = sum(float(a[f"ahu_flow_rates_{j}"]) for j in range(na))
            pb = preheat_by_hr[h]
            pb[0] += on_cnt; pb[1] += loss; pb[2] += g_w; pb[3] += fl

        if occ > 0:
            occ_total_zone_steps += nz
            occ_released_zone_steps += sum(1 for lo in low if lo < 292.0)
            occ_unrel_above_21_zone_steps += sum(1 for e, lo in zip(est, low) if lo >= 293.0 and e > 294.25)

        for j in range(na):
            if float(a[f"ahu_run_cmds_{j}"]) > 0.5:
                od = sum(1 for z in members[j] if dampers[z] > 0.15)
                open_dampers_count_when_on.append(od / len(members[j]))
                vc = sum(1 for z in members[j] if valves[z] > 0.01)
                ahu_on_few_cold[0] += 1
                if vc <= 2: ahu_on_few_cold[1] += 1
                if vc <= 1: ahu_on_few_cold[2] += 1

    print(f"  Water when heating (n={len(water_list)}): mean={sum(water_list)/max(len(water_list),1):.1f} K, min={min(water_list):.1f}, max={max(water_list):.1f} | dp>=12 & water<340: {water_under_340_while_dp_gt_12} | comf_steps={comf_loss_steps} (water<340: {water_under_340_while_comf_loss})")
    print(f"  Avg frac of zones w/ damper>0.15 when AHU ON: {100*sum(open_dampers_count_when_on)/max(len(open_dampers_count_when_on),1):.1f}%")
    print(f"  AHU ON w/ <=2 valves open: {ahu_on_few_cold[1]}/{ahu_on_few_cold[0]} ({100*ahu_on_few_cold[1]/max(ahu_on_few_cold[0],1):.1f}%), <=1 valve: {ahu_on_few_cold[2]}/{ahu_on_few_cold[0]} ({100*ahu_on_few_cold[2]/max(ahu_on_few_cold[0],1):.1f}%)")
    print(f"  Occ zone-steps: released={100*occ_released_zone_steps/occ_total_zone_steps:.1f}%, unrel>21.1C={100*occ_unrel_above_21_zone_steps/occ_total_zone_steps:.1f}%")
    print(f"  Preheat by hour (00..05): " + " | ".join(f"{h:02d}h:on={preheat_by_hr[h][0]},loss={preheat_by_hr[h][1]:.1f}" for h in range(6)))
    print(f"  First 10 preheat starts: {[(t, round(mn,1), round(av,1), round(o,1)) for t,mn,av,o in preheat_start_hours[:10]]}")

    occ_day_gas = []
    occ_day_oa = []
    occ_day_dt = []
    for i in range(n):
        h = int(rew[i]["timestamp"][11:13])
        if 8 <= h < 18 and float(rew[i]["total_occupancy"]) > 0:
            month = int(rew[i]["timestamp"][5:7])
            g_price = GAS_PRICE_BY_MONTH[month - 1] / GAS_KWH_PER_KFT3
            g_w = float(rew[i]["natural_gas_energy_cost"]) / g_price * 12000.0
            rec_c = float(ahu[i]["recirculation_temp"]) - 273.15
            out_c = float(ahu[i]["outside_air"]) - 273.15
            cont = acts[i]["continuous"]
            oa_w = 0.0
            for j in range(na):
                if float(ahu[i][f"ahu_run_cmds_{j}"]) > 0.5:
                    flow = float(ahu[i][f"ahu_flow_rates_{j}"])
                    r_frac = min(0.7, 0.5 * (cont[3 * j + 2] + 1.0))
                    oa_w += flow * (1.0 - r_frac) * AIR_WK * max(0.0, rec_c - out_c)
            occ_day_gas.append(g_w)
            occ_day_oa.append(oa_w)
            occ_day_dt.append(rec_c - out_c)
    mg = sum(occ_day_gas)/len(occ_day_gas)
    moa = sum(occ_day_oa)/len(occ_day_oa)
    mdt = sum(occ_day_dt)/len(occ_day_dt)
    print(f"  Daytime 08-18 occ (n={len(occ_day_gas)}): dT={mdt:.1f}K, gas={mg:.0f}W, OA_vent={moa:.0f}W ({100*moa/mg:.1f}%), residual(envelope-gains)={mg-moa:.0f}W ({100*(mg-moa)/mg:.1f}%)")
