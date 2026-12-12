"""A/B test runner: StableCoolingEconomizer (A) vs SpatialRCGraphEconomizer (B).

Idea 2: Geometry-Informed Multi-Zone Coupled Spatial RC-Graph extracted from
building_meta_data["zone_map"] (exterior wall perimeter L_ext + inter-zone
shared partition walls L_ij) with online pooled 2-parameter RLS identification
of shared wall conductivities (theta_ext, theta_int).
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
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"D:\chatbot\Smart-Building-Kaggle\0.Other Agent\StableCoolingEconomizer - Kaggle submission.ipynb")
OUT_ROOT = Path(__file__).resolve().parent / "results"

CASES = {
    "fairbanks_1": "building_train_1/fairbanks_1",
    "fairbanks_2": "building_train_2/fairbanks_2",
}


def load_baseline_class():
    raw = NB_PATH.read_bytes()
    nb = json.loads(raw)
    # Cells 2..7 define HeatBalanceDispatchPolicy .. StableCoolingEconomizer
    code_cells = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        code_cells.append((idx, src))
    scope = {}
    for idx, src in code_cells:
        exec(compile(src, f"{NB_PATH}#cell_{idx}", "exec"), scope)
    return scope["StableCoolingEconomizer"], hashlib.sha256(raw).hexdigest()


def build_spatial_rc_class(BasePolicy, enable_spatial=True):
    import numpy as np

    class SpatialRCGraphEconomizer(BasePolicy):
        """StableCoolingEconomizer augmented with a geometry-informed Spatial RC-Graph.

        Extracts exterior facade weights w_ext[i] and symmetric inter-zone shared
        wall weights W_int[i, j] directly from building_meta_data['zone_map'],
        identifies shared wall conductivities (theta_ext, theta_int) online via
        pooled first-difference RLS across all zones, and subtracts deterministic
        wall heat fluxes from both the thermal observer and CleanDrift departure
        residual.
        """

        RC_ENABLED = bool(enable_spatial)
        RC_MAX_WALL_CELLS = 8
        RC_FORGET = 0.9985
        RC_THETA_MAX = 4.0
        RC_PRIOR_EXT = 0.0
        RC_PRIOR_INT = 0.0
        RC_PRIOR_PREC = 1e4  # gentle ridge prior in W^2 units before sufficient excitation
        RC_MIN_UPDATES = 12  # wait for 1 hour of clean pooled samples before applying flux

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
            """Extract exterior facade and inter-zone shared wall geometric weights.

            Grid encoding in sbsim zone_map:
              0 = interior room air (0.2 m x 0.2 m cells, 3.0 m ceiling)
              1 = wall cells (interior partitions & exterior envelope)
              2 = exterior / outside air

            For each interior boundary face touching wall thickness d cells
            (0.2 * d m), geometric factor A / L = (0.2 * 3.0) / (0.2 * d) = 3.0 / d (m).
            """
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

                # Map 1-based component tag -> zone array index (matching _floor_areas)
                tag_to_zone = np.full(len(sizes) + 1, -1, dtype=np.int32)
                for i, zname in enumerate(self.zones):
                    m = re.search(r"(\d+)$", zname)
                    num = int(m.group(1)) - 1 if m else i
                    if 0 <= num < len(sizes):
                        tag_to_zone[num + 1] = i

                # Pad grid with outside=2 so out-of-bounds is treated as exterior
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

                # Raycast in 4 cardinal directions through wall cells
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
                            np.add.at(w_ext, zs, 3.0 / d)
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
                        still_wall = active & W[rr0:rr1, cc0:cc1]
                        active = still_wall
                        if not np.any(active):
                            break

                # Symmetrize W_int (each shared face was counted from both sides -> average)
                W_int = 0.5 * (W_int + W_int.T)
                np.fill_diagonal(W_int, 0.0)
                return w_ext, W_int
            except Exception:
                return w_ext, W_int

        def reset(self):
            super().reset()
            self._rc_theta = np.array([self.RC_PRIOR_EXT, self.RC_PRIOR_INT], dtype=float)
            self._rc_H = np.eye(2, dtype=float) * self.RC_PRIOR_PREC
            self._rc_b = self._rc_H @ self._rc_theta
            self._rc_updates = 0
            self._rc_out_hist = []
            self._rc_cur_out = np.full(self.nz, 290.0, dtype=float)
            self._rc_last_phi_ext = None
            self._rc_last_phi_int = None
            self._rc_last_qraw = None
            self._rc_last_mode = None
            self._rc_last_seen_temp = None
            self._rc_pending_rls = None
            self._rc_flux_override = None
            self.stats["rc_updates"] = 0
            self.stats["rc_theta_ext"] = 0.0
            self.stats["rc_theta_int"] = 0.0

        def _rc_flux(self, temps, outside_z):
            if not getattr(self, "rc_has_graph", False) or self._rc_updates < self.RC_MIN_UPDATES:
                return np.zeros(self.nz, dtype=float)
            te, ti = float(self._rc_theta[0]), float(self._rc_theta[1])
            q_ext = te * self.w_ext * (outside_z - temps)
            q_int = ti * (self.W_int @ temps - self.W_deg * temps)
            return q_ext + q_int

        def _rc_active_out(self, obs):
            outs = np.array([
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                if c is not None else 290.0
                for c in self.outside_col
            ], dtype=float)
            return outs[self.zone_ahu] if len(outs) else np.full(self.nz, 290.0, dtype=float)

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            # Compute spatial flux for the step that produced `reading` (t-2 -> t-1)
            q_sp_step = np.zeros(self.nz, dtype=float)
            phi_ext_cur = None
            phi_int_cur = None
            q_raw_cur = None
            mode_cur = None

            if (
                getattr(self, "rc_has_graph", False)
                and seen_before is not None
                and len(self.applied) >= 2
                and len(self._rc_out_hist) >= 2
            ):
                out_step = self._rc_out_hist[-2]
                t_mid = 0.5 * (seen_before + reading)
                phi_ext_cur = self.w_ext * (out_step - t_mid)
                phi_int_cur = (self.W_int @ t_mid) - self.W_deg * t_mid
                q_sp_step = self._rc_flux(t_mid, out_step)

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

            # Supply exact step-(t-2->t-1) spatial flux to parent._observe via _mode_load
            # without double-counting or mutating self.load.
            self._rc_flux_override = q_sp_step
            try:
                super()._observe(reading)
            finally:
                self._rc_flux_override = None

            # Subtract spatial flux from CleanDrift physical load cd_q_cur so wall
            # conduction & outdoor swings do not mimic 70 W departure steps!
            if self.cd_q_cur is not None and np.any(q_sp_step != 0.0):
                self.cd_q_cur = self.cd_q_cur - q_sp_step

            # Stage clean first-difference data for pooled RLS update in _sense
            self._rc_pending_rls = None
            if (
                phi_ext_cur is not None
                and self._rc_last_phi_ext is not None
                and self._rc_last_mode == mode_cur
            ):
                dphi_ext = phi_ext_cur - self._rc_last_phi_ext
                dphi_int = phi_int_cur - self._rc_last_phi_int
                dq_raw = q_raw_cur - self._rc_last_qraw
                clean = ~self.cd_disturbed
                self._rc_pending_rls = (dphi_ext, dphi_int, dq_raw, clean)

            if phi_ext_cur is not None:
                self._rc_last_phi_ext = phi_ext_cur
                self._rc_last_phi_int = phi_int_cur
                self._rc_last_qraw = q_raw_cur
                self._rc_last_mode = mode_cur

        def _sense(self, obs):
            # Update pooled 2-parameter spatial conductivity RLS on zero-headcount-change steps
            prev_c1, prev_c2 = self.count_1, self.count_2
            if (
                getattr(self, "rc_has_graph", False)
                and self._rc_pending_rls is not None
                and prev_c1 is not None
                and prev_c2 is not None
                and int(round(prev_c1 - prev_c2)) == 0
            ):
                dphi_ext, dphi_int, dq_raw, clean = self._rc_pending_rls
                # Reject extreme outlier jumps (> 500 W) when updating wall conductivities
                ok = clean & np.isfinite(dq_raw) & (np.abs(dq_raw) < 500.0)
                if int(np.sum(ok)) >= 4:
                    X = np.stack((dphi_ext[ok], dphi_int[ok]), axis=1)
                    y = dq_raw[ok]
                    # Huber-like clipping on residual relative to current theta
                    pred = X @ self._rc_theta
                    res = np.clip(y - pred, -120.0, 120.0)
                    y_clip = pred + res
                    self._rc_H = self.RC_FORGET * self._rc_H + (X.T @ X)
                    self._rc_b = self.RC_FORGET * self._rc_b + (X.T @ y_clip)
                    # Solve 2x2 normal equations with non-negativity projection
                    try:
                        theta = np.linalg.solve(self._rc_H + 1e-6 * np.eye(2), self._rc_b)
                    except np.linalg.LinAlgError:
                        theta = self._rc_theta
                    theta = np.clip(theta, 0.0, self.RC_THETA_MAX)
                    self._rc_theta = theta
                    self._rc_updates += 1
                    self.stats["rc_updates"] = self._rc_updates
                    self.stats["rc_theta_ext"] = float(theta[0])
                    self.stats["rc_theta_int"] = float(theta[1])
            self._rc_pending_rls = None
            super()._sense(obs)

        def _decide(self, obs):
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            self._rc_cur_out = self._rc_active_out(obs_arr)
            # Record outside temperature aligned with this step's action
            self._rc_out_hist.append(self._rc_cur_out.copy())
            if len(self._rc_out_hist) > 6:
                del self._rc_out_hist[0]
            return super()._decide(obs)

        def _mode_load(self, mode):
            base = super()._mode_load(mode)
            if not getattr(self, "rc_has_graph", False):
                return base
            if self._rc_flux_override is not None:
                return base + self._rc_flux_override
            if self._rc_updates < self.RC_MIN_UPDATES:
                return base
            temps = self.seen if self.seen is not None else np.full(self.nz, 294.0)
            return base + self._rc_flux(temps, self._rc_cur_out)

    return SpatialRCGraphEconomizer


def run_single(case_key, arm, steps, seed=42):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)

    import numpy as np
    from smart_buildings import evaluate as ev

    BasePolicy, nb_sha = load_baseline_class()
    if arm == "A":
        PolicyCls = BasePolicy
        policy_name = "StableCoolingEconomizer"
    elif arm == "B":
        PolicyCls = build_spatial_rc_class(BasePolicy, enable_spatial=True)
        policy_name = "SpatialRCGraphEconomizer"
    elif arm == "B0":
        PolicyCls = build_spatial_rc_class(BasePolicy, enable_spatial=False)
        policy_name = "SpatialRCGraphEconomizer_ZeroParity"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    case_rel = CASES[case_key]
    config_path = KIT / "smart_buildings" / "training_scenarios" / case_rel / "config.gin"
    assert config_path.exists(), f"Missing config: {config_path}"

    random.seed(seed)
    np.random.seed(seed)
    env = ev.load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = ev.create_building_meta_data(env, config_path.parent)
    policy = ev.initialize_policy(PolicyCls, metadata, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    wall = time.perf_counter() - t0

    assert res["num_steps"] == steps, (res["num_steps"], steps)
    assert np.isfinite(tracker.rewards).all(), "Non-finite rewards!"

    # Extract comfort / energy / carbon breakdown & occupancy hash from tracker
    occ_sig = hashlib.sha256()
    for o in tracker.occupancy:
        occ_sig.update(f"{float(o):.3f};".encode())

    comp_sums = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v)

    diag = {}
    if hasattr(policy, "experiment_diagnostics"):
        diag = policy.experiment_diagnostics()

    out = {
        "case": case_rel,
        "case_key": case_key,
        "arm": arm,
        "policy": policy_name,
        "notebook_sha256": nb_sha,
        "steps": steps,
        "seed": seed,
        "score": float(-res["mean_reward"]),
        "total_reward": float(res["total_reward"]),
        "wall_seconds": round(wall, 2),
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "reward_component_sums": {k: round(v, 5) for k, v in comp_sums.items()},
        "occupancy_sha256": occ_sig.hexdigest(),
        "rc_updates": int(policy.stats.get("rc_updates", 0)),
        "rc_theta_ext": float(policy.stats.get("rc_theta_ext", 0.0)),
        "rc_theta_int": float(policy.stats.get("rc_theta_int", 0.0)),
        "diagnostics": diag,
    }
    return out


def summarize_results(out_dir):
    summary = {"cases": {}}
    for ck in CASES:
        fa = out_dir / f"{ck}_A.json"
        fb = out_dir / f"{ck}_B.json"
        if fa.exists() and fb.exists():
            a = json.loads(fa.read_text(encoding="utf-8"))
            b = json.loads(fb.read_text(encoding="utf-8"))
            pct = (b["score"] - a["score"]) / a["score"] * 100.0
            summary["cases"][ck] = {
                "score_A": a["score"],
                "score_B": b["score"],
                "delta_pct": round(pct, 4),
                "comps_A": a.get("reward_component_sums", {}),
                "comps_B": b.get("reward_component_sums", {}),
                "occ_match": a["occupancy_sha256"] == b["occupancy_sha256"],
                "guarded_A": a["guarded_steps"],
                "guarded_B": b["guarded_steps"],
                "rc_theta_ext": b["rc_theta_ext"],
                "rc_theta_int": b["rc_theta_int"],
                "rc_updates": b["rc_updates"],
                "wall_A": a["wall_seconds"],
                "wall_B": b["wall_seconds"],
            }
    if len(summary["cases"]) == len(CASES):
        mean_a = sum(v["score_A"] for v in summary["cases"].values()) / len(CASES)
        mean_b = sum(v["score_B"] for v in summary["cases"].values()) / len(CASES)
        summary["mean_A"] = mean_a
        summary["mean_B"] = mean_b
        summary["mean_delta_pct"] = round((mean_b - mean_a) / mean_a * 100.0, 4)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "worker", "launch"], required=True)
    parser.add_argument("--case", choices=list(CASES.keys()), default="fairbanks_1")
    parser.add_argument("--arm", choices=["A", "B", "B0"], default="A")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        print("Running 288-step smoke + parity test on fairbanks_2...", flush=True)
        r_a = run_single("fairbanks_2", "A", steps=288)
        r_b0 = run_single("fairbanks_2", "B0", steps=288)
        r_b = run_single("fairbanks_2", "B", steps=288)
        parity_diff = abs(r_a["score"] - r_b0["score"])
        assert parity_diff == 0.0, f"Zero-spatial parity failed: {parity_diff}"
        assert r_a["occupancy_sha256"] == r_b["occupancy_sha256"], "Occupancy mismatch!"
        assert r_b["guarded_steps"] == 0, f"Guarded steps: {r_b['guarded_steps']}"
        print(json.dumps({
            "parity_diff": parity_diff,
            "A_score": r_a["score"],
            "B_score": r_b["score"],
            "delta_pct": round((r_b["score"] - r_a["score"]) / r_a["score"] * 100.0, 4),
            "A_wall_288": r_a["wall_seconds"],
            "B_wall_288": r_b["wall_seconds"],
            "rc_updates": r_b["rc_updates"],
            "rc_theta_ext": round(r_b["rc_theta_ext"], 4),
            "rc_theta_int": round(r_b["rc_theta_int"], 4),
            "guarded_B": r_b["guarded_steps"],
        }, indent=2), flush=True)
        return

    if args.mode == "worker":
        res = run_single(args.case, args.arm, steps=args.steps)
        out_file = args.out / f"{args.case}_{args.arm}.json"
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({
            "done": f"{args.case}_{args.arm}",
            "score": res["score"],
            "wall_s": res["wall_seconds"],
            "guarded": res["guarded_steps"],
            "theta_ext": round(res["rc_theta_ext"], 4),
            "theta_int": round(res["rc_theta_int"], 4),
        }), flush=True)
        return

    if args.mode == "launch":
        py = sys.executable
        script = str(Path(__file__).resolve())
        jobs = [(ck, arm) for ck in CASES for arm in ("A", "B")]
        procs = []
        t0 = time.perf_counter()
        for ck, arm in jobs:
            log_path = args.out / f"{ck}_{arm}.log"
            lf = log_path.open("w", encoding="utf-8")
            p = subprocess.Popen(
                [py, script, "--mode", "worker", "--case", ck, "--arm", arm,
                 "--steps", str(args.steps), "--out", str(args.out)],
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            procs.append((ck, arm, p, lf))
        status = {}
        for ck, arm, p, lf in procs:
            rc = p.wait()
            lf.close()
            status[f"{ck}_{arm}"] = rc
        summary = summarize_results(args.out)
        summary["return_codes"] = status
        summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
