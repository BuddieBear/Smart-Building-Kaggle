"""Package SCE_ArrivalCap_DualZero + SpatialRCGraphV2 into a single clean Kaggle submission notebook
and smoke-test on both 1-floor shipped and 2-floor OOD scenarios."""
import copy
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
TPL_NB = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796958163711_96c2c29c.ipynb")
OUT_NB = BASE / "sce-arrivalcap-dualzero-spatialrc-kaggle-submission.ipynb"

SPATIAL_V2_CELL = '''import math
import re
import numpy as np


class SCE_ArrivalCap_DualZero_SpatialRC(SCE_ArrivalCap_DualZero):
    """SCE_ArrivalCap_DualZero augmented with Geometry-Informed Spatial RC-Graph v2.

    1. Wall Thermal Capacitance Lag: 1st-order RC low-pass filter on exterior wall
       driving temperature (alpha_ext=0.05) and interior partition wall temperatures
       (alpha_int=0.08), matching sbsim finite-difference wall CVs.
    2. Endogeneity-Free Instrumental-Variable Identification: uses exogenous wall
       temperature changes (d_tilde_out and neighbor d_tilde_T_j) + lagged own-room
       temperature so StochasticConvectionSimulator air-shuffle noise cannot bias theta.
    3. Exact Bumpless Transfer: compensates self.load, self.cd_q_prev, and
       self.pre_event_load after parent _sense so online theta updates never inject
       load spikes or departure-residual discontinuities.
    """

    RC_ENABLED = True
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
                m = re.search(r"(\\d+)$", zname)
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
        self._rc_H_diag = np.full(2, self.RC_PRIOR_PREC, dtype=float)
        self._rc_b_diag = np.zeros(2, dtype=float)
        self._rc_updates = 0

        self._rc_wall_out = None
        self._rc_wall_room = None
        self._rc_wall_hist = []
        self._rc_cur_out = np.full(self.nz, 290.0, dtype=float)

        self._rc_prev_wout = None
        self._rc_prev_wroom = None
        self._rc_prev_temp = None
        self._rc_prev_qraw = None
        self._rc_prev_mode = None
        self._rc_last_phi = None
        self._rc_prev_phi = None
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

        self._rc_pending_rls = None
        if (
            phi_ext_cur is not None
            and self._rc_prev_wout is not None
            and self._rc_prev_mode == mode_cur
        ):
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
        pending = self._rc_pending_rls
        self._rc_pending_rls = None

        # Run all parent departure/arrival observers first in the consistent pre-update theta frame
        super()._sense(obs)

        if (
            getattr(self, "rc_has_graph", False)
            and pending is not None
            and prev_c1 is not None
            and prev_c2 is not None
            and int(round(prev_c1 - prev_c2)) == 0
        ):
            dphi_ext, dphi_int, z_ext, z_int, dq_raw, clean = pending
            ok = clean & np.isfinite(dq_raw) & (np.abs(dq_raw) < 450.0)
            if int(np.sum(ok)) >= 4:
                de, di = dphi_ext[ok], dphi_int[ok]
                ze, zi = z_ext[ok], z_int[ok]
                y = dq_raw[ok]

                res_e = np.clip(y - self._rc_theta_raw[1] * di - self._rc_theta_raw[0] * de, -100.0, 100.0)
                ye = self._rc_theta_raw[0] * de + res_e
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
                    shift = self._rc_last_phi @ d_eff
                    self.load = self.load - shift
                    if self.cd_q_prev is not None:
                        self.cd_q_prev = self.cd_q_prev - shift
                    if getattr(self, "pre_event_load", None) is not None and self._rc_prev_phi is not None:
                        self.pre_event_load = self.pre_event_load - (self._rc_prev_phi @ d_eff)
                self._rc_theta_eff = new_eff

                self.stats["rc_updates"] = self._rc_updates
                self.stats["rc_theta_ext"] = float(self._rc_theta_eff[0])
                self.stats["rc_theta_int"] = float(self._rc_theta_eff[1])

    def _decide(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        cur_out = self._rc_active_out(obs_arr)
        self._rc_cur_out = cur_out
        if self._rc_wall_out is None:
            init_t = self.seen if self.seen is not None else np.full(self.nz, 294.0)
            self._rc_wall_out = 0.5 * (cur_out + init_t)
        else:
            self._rc_wall_out = (
                (1.0 - self.RC_ALPHA_EXT) * self._rc_wall_out
                + self.RC_ALPHA_EXT * cur_out
            )
        action = super()._decide(obs)
        wroom = (
            self._rc_wall_room.copy()
            if self._rc_wall_room is not None
            else np.full(self.nz, 294.0)
        )
        self._rc_wall_hist.append((self._rc_wall_out.copy(), wroom))
        if len(self._rc_wall_hist) > 6:
            del self._rc_wall_hist[0]
        return action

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
'''


def main():
    nb = json.loads(TPL_NB.read_text(encoding="utf-8"))
    out_nb = copy.deepcopy(nb)

    # Update Cell 0 intro markdown only; keep Cell 1 (kaggle_evaluation) & metadata 100% untouched!
    out_nb["cells"][0]["source"] = [
        "# SCE_ArrivalCap_DualZero_SpatialRC (v2)\n",
        "\n",
        "Combines `SCE_ArrivalCap_DualZero` (`StableCoolingEconomizer` + `ArrivalCapDualZeroMixin`) with `SpatialRCGraphV2` (wall-capacitance RC lag filter, endogeneity-free instrumental-variable identification, and exact bumpless transfer extracted from `zone_map`).\n",
    ]

    spatial_cell = {
        "cell_type": "code",
        "execution_count": None,
        "id": "spatial-rc-graph-v2-on-sce-arrivalcap",
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in SPATIAL_V2_CELL.splitlines()],
    }

    last_src = "".join(out_nb["cells"][-1]["source"])
    last_src_new, cnt = re.subn(
        r"class SubmissionPolicy\([^,]+,",
        "class SubmissionPolicy(SCE_ArrivalCap_DualZero_SpatialRC,",
        last_src,
    )
    assert cnt == 1, f"Expected 1 SubmissionPolicy replacement, got {cnt}"
    out_nb["cells"][-1]["source"] = [ln + "\n" for ln in last_src_new.splitlines()]
    out_nb["cells"].insert(len(out_nb["cells"]) - 1, spatial_cell)

    OUT_NB.write_text(json.dumps(out_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()
    print(f"Wrote: {OUT_NB} | cells={len(out_nb['cells'])} | sha256={sha}")

    # Smoke-test 144 steps on both 1-floor shipped and 2-floor OOD
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev

    scope = {}
    for idx, cell in enumerate(out_nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{OUT_NB.name}#cell_{idx}", "exec"), scope)
    NbPolicy = scope["SCE_ArrivalCap_DualZero_SpatialRC"]

    for name, cfg in [
        ("fairbanks_2_1floor", KIT / "smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin"),
        ("fb_961800_2floor", BASE / "local_12jobs/scenarios/fb_961800/config.gin"),
    ]:
        random.seed(42)
        np.random.seed(42)
        env = ev.load_hybrid_environment(cfg)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, cfg.parent)
        policy = ev.initialize_policy(NbPolicy, meta, env.action_spec())
        tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        res = ev.run_policy(env, tracker, policy, 144)
        assert res["num_steps"] == 144 and np.isfinite(tracker.rewards).all()
        assert policy.stats.get("guarded_steps", 0) == 0, policy.stats
        assert policy.rc_has_graph and policy.stats.get("rc_updates", 0) > 0, policy.stats
        print(
            f"[SMOKE_OK] {name} | score={-res['mean_reward']:.6f} | guarded={policy.stats.get('guarded_steps', 0)} | "
            f"rc_upd={policy.stats['rc_updates']} | th=({policy.stats['rc_theta_ext']:.4f}, {policy.stats['rc_theta_int']:.4f}) | "
            f"az_rel={policy.stats.get('az_released_steps', 0)}"
        )


if __name__ == "__main__":
    main()
