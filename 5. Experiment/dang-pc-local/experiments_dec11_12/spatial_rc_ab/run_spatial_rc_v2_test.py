"""SpatialRCGraphV2 A/B test on the 4 key 2-floor OOD cases (atl_961800, fb_961800, fb_962000, phx_961700).

Fixes the 3 root causes diagnosed on 2-floor OOD buildings:
1. Wall Thermal Capacitance Lag: 1st-order RC low-pass filter on exterior wall
   driving temperature (alpha_ext=0.05) and interior partition wall temperatures
   (alpha_int=0.08), matching sbsim's 0.43 MJ/m3K finite-difference wall CVs.
2. Endogeneity-Free Instrumental-Variable Identification: uses exogenous changes
   (d_tilde_out and neighbor d_tilde_T_j) + lagged own-room temperature so
   StochasticConvectionSimulator room-air shuffle noise cannot bias theta -> 0.
3. Exact Bumpless Transfer: compensates self.load and self.cd_q_prev whenever
   theta updates online so parameter updates never inject artificial load spikes.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
LOC_DIR = BASE / "local_12jobs"
V1_RES = LOC_DIR / "results"
V2_RES = BASE / "v2_ood_results"

TARGET_CASES = ["atl_961800", "fb_961800", "fb_962000", "phx_961700"]


def build_spatial_rc_v2_class(BasePolicy, enable_spatial=True):
    import numpy as np

    class SpatialRCGraphV2Economizer(BasePolicy):
        """StableCoolingEconomizer + Wall-Lag, IV-Identified, Bumpless Spatial RC-Graph."""

        RC_ENABLED = bool(enable_spatial)
        RC_MAX_WALL_CELLS = 8
        RC_ALPHA_EXT = 0.05       # ~1.6h exterior facade thermal-mass lag (0.43 MJ/m3K wall CV)
        RC_ALPHA_INT = 0.08       # ~1.0h interior partition wall thermal-mass lag
        RC_FORGET = 0.999
        RC_THETA_MAX = 0.70       # physical effective U*d bound after surface film resistance
        RC_PRIOR_PREC = 2e4       # ridge precision for smooth early convergence
        RC_MIN_UPDATES = 24       # 2 hours warm-up before activating flux
        RC_CONF_HALF = 96.0       # smooth confidence ramp (half-weight at 8 clean hours)

        def __init__(self, building_meta_data, action_spec=None):
            super().__init__(building_meta_data, action_spec=action_spec)
            self.w_ext, self.W_int = self._extract_spatial_graph(
                building_meta_data.get("zone_map")
            )
            self.W_deg = self.W_int.sum(axis=1)
            self.rc_has_graph = bool(
                self.RC_ENABLED
                and (np.any(self.w_ext > 0.0) or np.any(self.W_deg > 0.0))
            )

        def _extract_spatial_graph(self, zone_map):
            n = self.nz
            w_ext = np.zeros(n, dtype=float)
            W_int = np.zeros((n, n), dtype=float)
            if zone_map is None or not self.RC_ENABLED:
                return w_ext, W_int
            try:
                grid = np.asarray(zone_map)
                if grid.ndim != 2 or grid.size > 6_000_000:
                    return w_ext, W_int
                interior = grid == 0
                wall = grid == 1
                outside = grid == 2
                rows, cols = grid.shape
                label = np.zeros((rows, cols), dtype=np.int32)
                sizes = []
                for start in np.flatnonzero(interior.ravel()):
                    r0, c0 = divmod(int(start), cols)
                    if label[r0, c0]:
                        continue
                    tag = len(sizes) + 1
                    label[r0, c0] = tag
                    stack = [(r0, c0)]
                    cnt = 0
                    while stack:
                        r, c = stack.pop()
                        cnt += 1
                        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                            if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                                label[rr, cc] = tag
                                stack.append((rr, cc))
                    sizes.append(cnt)
                if len(sizes) != n:
                    return w_ext, W_int

                tag_to_zone = np.full(len(sizes) + 1, -1, dtype=np.int32)
                for i, zname in enumerate(self.zones):
                    m = re.search(r"(\d+)$", zname)
                    num = int(m.group(1)) - 1 if m else i
                    if 0 <= num < len(sizes):
                        tag_to_zone[num + 1] = i

                pad = self.RC_MAX_WALL_CELLS + 2
                L = np.full((rows + 2 * pad, cols + 2 * pad), -1, dtype=np.int32)
                W = np.zeros_like(L, dtype=bool)
                O = np.ones_like(L, dtype=bool)
                mapped = np.where(label > 0, tag_to_zone[label], -1)
                L[pad:pad + rows, pad:pad + cols] = mapped
                W[pad:pad + rows, pad:pad + cols] = wall
                O[pad:pad + rows, pad:pad + cols] = outside

                R0, R1 = pad, pad + rows
                C0, C1 = pad, pad + cols
                src_z = L[R0:R1, C0:C1]
                is_room = src_z >= 0

                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    active = is_room & W[R0 + dr:R1 + dr, C0 + dc:C1 + dc]
                    if not np.any(active):
                        continue
                    for d in range(1, self.RC_MAX_WALL_CELLS + 1):
                        rr0, rr1 = R0 + (d + 1) * dr, R1 + (d + 1) * dr
                        cc0, cc1 = C0 + (d + 1) * dc, C1 + (d + 1) * dc
                        hit_out = active & O[rr0:rr1, cc0:cc1]
                        if np.any(hit_out):
                            zs = src_z[hit_out]
                            # Account for surface convective film resistance (~0.5 wall-cell equivalent)
                            np.add.at(w_ext, zs, 3.0 / (d + 0.5))
                            active = active & (~hit_out)
                        dst_z = L[rr0:rr1, cc0:cc1]
                        hit_room = active & (dst_z >= 0)
                        if np.any(hit_room):
                            z1 = src_z[hit_room]
                            z2 = dst_z[hit_room]
                            diff = z1 != z2
                            if np.any(diff):
                                np.add.at(W_int, (z1[diff], z2[diff]), 3.0 / d)
                            active = active & (~hit_room)
                        active = active & W[rr0:rr1, cc0:cc1]
                        if not np.any(active):
                            break

                W_int = 0.5 * (W_int + W_int.T)
                np.fill_diagonal(W_int, 0.0)
                return w_ext, W_int
            except Exception:
                return w_ext, W_int

        def reset(self):
            super().reset()
            self._rc_theta_raw = np.zeros(2, dtype=float)
            self._rc_theta_eff = np.zeros(2, dtype=float)
            # Decoupled 2-channel IV accumulators (prevents collinearity sign-flip!)
            self._rc_H_diag = np.full(2, self.RC_PRIOR_PREC, dtype=float)
            self._rc_b_diag = np.zeros(2, dtype=float)
            self._rc_updates = 0

            # Filtered wall-node temperatures
            self._rc_wall_out = None      # filtered outdoor wall driving temp (nz,)
            self._rc_wall_room = None     # filtered zone temp for neighbor partition walls (nz,)
            self._rc_wall_hist = []       # history of (wall_out, wall_room) aligned with self.applied
            self._rc_cur_out = np.full(self.nz, 290.0, dtype=float)

            # Lagged state for IV first-difference identification
            self._rc_prev_wout = None
            self._rc_prev_wroom = None
            self._rc_prev_temp = None
            self._rc_prev_qraw = None
            self._rc_prev_mode = None
            self._rc_last_phi = None      # (nz, 2) at latest observed state for bumpless transfer
            self._rc_prev_phi = None      # (nz, 2) one step earlier for cd_q_prev bumpless transfer
            self._rc_pending_rls = None
            self._rc_flux_override = None

            self.stats["rc_updates"] = 0
            self.stats["rc_theta_ext"] = 0.0
            self.stats["rc_theta_int"] = 0.0

        def _rc_phi(self, temps, wall_out, wall_room):
            phi_ext = self.w_ext * (wall_out - temps)
            phi_int = (self.W_int @ wall_room) - self.W_deg * temps
            return phi_ext, phi_int

        def _rc_flux_from_phi(self, phi_ext, phi_int):
            if not getattr(self, "rc_has_graph", False) or self._rc_updates < self.RC_MIN_UPDATES:
                return np.zeros(self.nz, dtype=float)
            return self._rc_theta_eff[0] * phi_ext + self._rc_theta_eff[1] * phi_int

        def _rc_active_out(self, obs):
            outs = np.array([
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                if c is not None else 290.0
                for c in self.outside_col
            ], dtype=float)
            return outs[self.zone_ahu] if len(outs) else np.full(self.nz, 290.0, dtype=float)

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            # Update filtered interior-wall room node using 1-step-old reading
            if self._rc_wall_room is None:
                self._rc_wall_room = reading.copy()
            else:
                self._rc_wall_room = (
                    (1.0 - self.RC_ALPHA_INT) * self._rc_wall_room
                    + self.RC_ALPHA_INT * reading
                )

            q_sp_step = np.zeros(self.nz, dtype=float)
            phi_ext_cur = None
            phi_int_cur = None
            wout_step = None
            wroom_step = None
            q_raw_cur = None
            mode_cur = None

            if (
                getattr(self, "rc_has_graph", False)
                and seen_before is not None
                and len(self.applied) >= 2
                and len(self._rc_wall_hist) >= 2
            ):
                wout_step, wroom_step = self._rc_wall_hist[-2]
                # Use seen_before (lagged room temp at start of interval) to avoid endogeneity!
                phi_ext_cur, phi_int_cur = self._rc_phi(seen_before, wout_step, wroom_step)
                q_sp_step = self._rc_flux_from_phi(phi_ext_cur, phi_int_cur)

                rec = self.applied[-2]
                g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
                mode_offset = self.mode_step if rec[3] else 0.0
                q_raw_cur = (
                    (reading - seen_before) / g_eff
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                    - mode_offset
                )
                mode_cur = bool(rec[3])

            self._rc_flux_override = q_sp_step
            try:
                super()._observe(reading)
            finally:
                self._rc_flux_override = None

            if self.cd_q_cur is not None and np.any(q_sp_step != 0.0):
                self.cd_q_cur = self.cd_q_cur - q_sp_step

            # Stage endogeneity-free IV regressors for _sense
            self._rc_pending_rls = None
            if (
                phi_ext_cur is not None
                and self._rc_prev_wout is not None
                and self._rc_prev_mode == mode_cur
            ):
                # Regressor uses lagged own-room change (seen_before - prev_temp)
                # Instrument uses ONLY exogenous wall changes (dwout and neighbor dwroom)
                # so measurement/convection shuffle noise in `reading` has ZERO correlation with Z!
                dphi_ext = phi_ext_cur - self._rc_prev_phi[:, 0]
                dphi_int = phi_int_cur - self._rc_prev_phi[:, 1]
                z_ext = self.w_ext * (wout_step - self._rc_prev_wout)
                z_int = self.W_int @ (wroom_step - self._rc_prev_wroom)
                dq_raw = q_raw_cur - self._rc_prev_qraw
                clean = ~self.cd_disturbed
                self._rc_pending_rls = (dphi_ext, dphi_int, z_ext, z_int, dq_raw, clean)

            if phi_ext_cur is not None:
                self._rc_prev_phi = (
                    self._rc_last_phi.copy()
                    if self._rc_last_phi is not None
                    else np.stack((phi_ext_cur, phi_int_cur), axis=1)
                )
                self._rc_last_phi = np.stack((phi_ext_cur, phi_int_cur), axis=1)
                self._rc_prev_wout = wout_step.copy()
                self._rc_prev_wroom = wroom_step.copy()
                self._rc_prev_temp = seen_before.copy()
                self._rc_prev_qraw = q_raw_cur.copy()
                self._rc_prev_mode = mode_cur

        def _sense(self, obs):
            prev_c1, prev_c2 = self.count_1, self.count_2
            if (
                getattr(self, "rc_has_graph", False)
                and self._rc_pending_rls is not None
                and prev_c1 is not None
                and prev_c2 is not None
                and int(round(prev_c1 - prev_c2)) == 0
            ):
                dphi_ext, dphi_int, z_ext, z_int, dq_raw, clean = self._rc_pending_rls
                ok = clean & np.isfinite(dq_raw) & (np.abs(dq_raw) < 450.0)
                if int(np.sum(ok)) >= 4:
                    de, di = dphi_ext[ok], dphi_int[ok]
                    ze, zi = z_ext[ok], z_int[ok]
                    y = dq_raw[ok]

                    # Residualize each channel against the other's current estimate,
                    # weighted by strictly exogenous instruments (ze, zi) with positive projection
                    res_e = np.clip(y - self._rc_theta_raw[1] * di - self._rc_theta_raw[0] * de, -100.0, 100.0)
                    ye = self._rc_theta_raw[0] * de + res_e
                    # Instrumental inner product: use ze where aligned with de (positive variance)
                    iv_e = np.sum(ze * de)
                    if iv_e > 1e-3:
                        self._rc_H_diag[0] = self.RC_FORGET * self._rc_H_diag[0] + iv_e
                        self._rc_b_diag[0] = self.RC_FORGET * self._rc_b_diag[0] + float(np.sum(ze * ye))

                    res_i = np.clip(y - self._rc_theta_raw[0] * de - self._rc_theta_raw[1] * di, -100.0, 100.0)
                    yi = self._rc_theta_raw[1] * di + res_i
                    iv_i = np.sum(zi * di)
                    if iv_i > 1e-3:
                        self._rc_H_diag[1] = self.RC_FORGET * self._rc_H_diag[1] + iv_i
                        self._rc_b_diag[1] = self.RC_FORGET * self._rc_b_diag[1] + float(np.sum(zi * yi))

                    raw_new = np.clip(self._rc_b_diag / np.maximum(self._rc_H_diag, 1.0), 0.0, self.RC_THETA_MAX)
                    self._rc_theta_raw = raw_new
                    self._rc_updates += 1

                    old_eff = self._rc_theta_eff.copy()
                    if self._rc_updates >= self.RC_MIN_UPDATES:
                        conf = float(self._rc_updates - self.RC_MIN_UPDATES) / (
                            float(self._rc_updates - self.RC_MIN_UPDATES) + self.RC_CONF_HALF
                        )
                        new_eff = conf * raw_new
                    else:
                        new_eff = np.zeros(2, dtype=float)

                    d_eff = new_eff - old_eff
                    if np.any(np.abs(d_eff) > 1e-12) and self._rc_last_phi is not None:
                        # Exact Bumpless Transfer: adjust self.load and self.cd_q_prev so
                        # changing theta_eff causes ZERO step discontinuity in total load!
                        self.load = self.load - (self._rc_last_phi @ d_eff)
                        if self.cd_q_prev is not None:
                            self.cd_q_prev = self.cd_q_prev - (self._rc_last_phi @ d_eff)
                    self._rc_theta_eff = new_eff

                    self.stats["rc_updates"] = self._rc_updates
                    self.stats["rc_theta_ext"] = float(self._rc_theta_eff[0])
                    self.stats["rc_theta_int"] = float(self._rc_theta_eff[1])

            self._rc_pending_rls = None
            super()._sense(obs)

        def _decide(self, obs):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            cur_out = self._rc_active_out(obs_arr)
            self._rc_cur_out = cur_out
            if self._rc_wall_out is None:
                # Initialize exterior wall midpoint temperature between initial room (~294K) and outside
                init_t = self.seen if self.seen is not None else np.full(self.nz, 294.0)
                self._rc_wall_out = 0.5 * (cur_out + init_t)
            else:
                self._rc_wall_out = (
                    (1.0 - self.RC_ALPHA_EXT) * self._rc_wall_out
                    + self.RC_ALPHA_EXT * cur_out
                )
            wroom = (
                self._rc_wall_room.copy()
                if self._rc_wall_room is not None
                else np.full(self.nz, 294.0)
            )
            self._rc_wall_hist.append((self._rc_wall_out.copy(), wroom))
            if len(self._rc_wall_hist) > 6:
                del self._rc_wall_hist[0]
            return super()._decide(obs)

        def _mode_load(self, mode):
            base = super()._mode_load(mode)
            if not getattr(self, "rc_has_graph", False):
                return base
            if self._rc_flux_override is not None:
                return base + self._rc_flux_override
            if self._rc_updates < self.RC_MIN_UPDATES or self._rc_wall_out is None or self._rc_wall_room is None:
                return base
            temps = self.seen if self.seen is not None else np.full(self.nz, 294.0)
            pe, pi = self._rc_phi(temps, self._rc_wall_out, self._rc_wall_room)
            return base + self._rc_flux_from_phi(pe, pi)

    return SpatialRCGraphV2Economizer


def run_worker(cid, steps=8640, seed=42):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)

    import numpy as np
    from smart_buildings import evaluate as ev
    from run_spatial_rc_ab import load_baseline_class

    manifest = {it["id"]: it for it in json.loads((LOC_DIR / "manifest.json").read_text(encoding="utf-8"))}
    item = manifest[cid]

    BaseCls, nb_sha = load_baseline_class()
    PolicyCls = build_spatial_rc_v2_class(BaseCls, enable_spatial=True)

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(item["config"])
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(PolicyCls, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    wall = time.perf_counter() - t0
    assert res["num_steps"] == steps and np.isfinite(tracker.rewards).all()

    occ_sig = hashlib.sha256()
    for o in tracker.occupancy:
        occ_sig.update(f"{float(o):.3f};".encode())

    comp_sums = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v)

    out = {
        "case_id": cid,
        "label": item["label"],
        "arm": "B2",
        "policy": "SpatialRCGraphV2Economizer",
        "notebook_sha256": nb_sha,
        "steps": steps,
        "seed": seed,
        "score": float(-res["mean_reward"]),
        "total_reward": float(res["total_reward"]),
        "wall_seconds": round(wall, 2),
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "occupancy_sha256": occ_sig.hexdigest(),
        "reward_component_sums": {k: round(v, 5) for k, v in comp_sums.items()},
        "rc_updates": int(policy.stats.get("rc_updates", 0)),
        "rc_theta_ext": float(policy.stats.get("rc_theta_ext", 0.0)),
        "rc_theta_int": float(policy.stats.get("rc_theta_int", 0.0)),
    }
    if steps == 8640:
        V2_RES.mkdir(parents=True, exist_ok=True)
        (V2_RES / f"{cid}_B2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[DONE] {cid}_B2 | score={out['score']:.7f} | {wall:.1f}s | guarded={out['guarded_steps']} | "
        f"th_eff=({out['rc_theta_ext']:.4f}, {out['rc_theta_int']:.4f})",
        flush=True,
    )
    return out


def summarize():
    V2_RES.mkdir(parents=True, exist_ok=True)
    summary = {"cases": {}}
    for cid in TARGET_CASES:
        fa = V1_RES / f"{cid}_A.json"
        fb1 = V1_RES / f"{cid}_B.json"
        fb2 = V2_RES / f"{cid}_B2.json"
        if fa.exists() and fb2.exists():
            a = json.loads(fa.read_text(encoding="utf-8"))
            b1 = json.loads(fb1.read_text(encoding="utf-8")) if fb1.exists() else None
            b2 = json.loads(fb2.read_text(encoding="utf-8"))
            pct_v2 = (b2["score"] - a["score"]) / a["score"] * 100.0
            pct_v1 = (b1["score"] - a["score"]) / a["score"] * 100.0 if b1 else None
            summary["cases"][cid] = {
                "label": a["label"],
                "score_A": a["score"],
                "score_V1": b1["score"] if b1 else None,
                "score_V2": b2["score"],
                "delta_v1_pct": round(pct_v1, 4) if pct_v1 is not None else None,
                "delta_v2_pct": round(pct_v2, 4),
                "occ_match": a["occupancy_sha256"] == b2["occupancy_sha256"],
                "guarded_V2": b2["guarded_steps"],
                "rc_theta_ext_v2": round(b2["rc_theta_ext"], 4),
                "rc_theta_int_v2": round(b2["rc_theta_int"], 4),
                "wall_V2": b2["wall_seconds"],
                "comps_A": a["reward_component_sums"],
                "comps_V2": b2["reward_component_sums"],
            }
    if len(summary["cases"]) == len(TARGET_CASES):
        ma = sum(v["score_A"] for v in summary["cases"].values()) / len(TARGET_CASES)
        mv2 = sum(v["score_V2"] for v in summary["cases"].values()) / len(TARGET_CASES)
        summary["mean_A"] = ma
        summary["mean_V2"] = mv2
        summary["mean_delta_v2_pct"] = round((mv2 - ma) / ma * 100.0, 4)
        summary["avg_case_delta_v2_pct"] = round(
            sum(v["delta_v2_pct"] for v in summary["cases"].values()) / len(TARGET_CASES), 4
        )
    (V2_RES / "v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "worker", "launch"], required=True)
    p.add_argument("--cid", default="atl_961800")
    p.add_argument("--steps", type=int, default=8640)
    args = p.parse_args()

    if args.mode == "smoke":
        out = run_worker("atl_961800", steps=144)
        assert out["guarded_steps"] == 0
        print("SMOKE_V2_OK", out["score"], out["rc_theta_ext"], out["rc_theta_int"])
        return

    if args.mode == "worker":
        run_worker(args.cid, steps=args.steps)
        return

    V2_RES.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    script = str(Path(__file__).resolve())
    t0 = time.perf_counter()

    def _exec(cid):
        log_f = V2_RES / f"{cid}_B2.log"
        with log_f.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [py, script, "--mode", "worker", "--cid", cid, "--steps", str(args.steps)],
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        summarize()
        print(f"[FINISHED] {cid}_B2 rc={proc.returncode}", flush=True)
        return proc.returncode

    with ThreadPoolExecutor(max_workers=4) as ex:
        rcs = list(ex.map(_exec, TARGET_CASES))

    s = summarize()
    s["return_codes"] = rcs
    s["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    (V2_RES / "v2_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2), flush=True)


if __name__ == "__main__":
    main()
