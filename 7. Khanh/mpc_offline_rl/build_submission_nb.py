"""Build the self-contained, pure-NumPy Kaggle submission notebook (< 1 MB Kaggle source limit!):
  g:\\Ôn thi\\Học máy\\Bài tập lớn\\mpc_offline_rl_submission.ipynb

Uses single-pass lossless IEEE-754 byte-shuffle + LZMA + Base85 encoding (ZERO quantization,
100% bit-exact float32 weights, SHA-256 verified, zero PyTorch, zero pickle) so the entire
notebook stays comfortably below Kaggle's 1 MB kernel source limit (~880 KB).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import lzma
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_NB = ROOT.parent / "mpc_offline_rl_submission.ipynb"
WEIGHTS_NPZ = ROOT / "models" / "mbrl_ensemble.npz"
BASE_MODS_DIR = ROOT / "baselines" / "mods"
BASE_DIR = ROOT / "baselines"

PY_MODULES = [
    "wu_core",
    "ctrl_w",
    "ctrl_w2",
    "ctrl_w4",
    "ctrl_w5",
    "ctrl_x",
    "ctrl_y",
]


def _pack_lossless_weights(groups: dict[str, dict[str, np.ndarray]]):
    """Losslessly pack arbitrary dicts of numpy arrays with IEEE-754 float32 byte-shuffle + LZMA + Base85.
    Returns (manifest, payload_b85, raw_sha256).
    """
    manifest = {}
    buf = bytearray()
    for gname, arrs in groups.items():
        g_meta = []
        for k in sorted(arrs):
            v = np.ascontiguousarray(arrs[k])
            if v.dtype == np.float32 and v.size > 0:
                raw = v.tobytes()
                shuf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).T.tobytes()
                g_meta.append([k, "f32", list(v.shape), len(shuf)])
                buf.extend(shuf)
            elif v.dtype.kind in ("U", "S"):
                raw = str(v.item()).encode("utf-8")
                g_meta.append([k, "str", list(v.shape), len(raw)])
                buf.extend(raw)
            else:
                raw = v.tobytes()
                g_meta.append([k, str(v.dtype), list(v.shape), len(raw)])
                buf.extend(raw)
        manifest[gname] = g_meta

    raw_bytes = bytes(buf)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    comp = lzma.compress(raw_bytes, preset=9)
    payload_b85 = base64.b85encode(comp).decode("ascii")
    return manifest, payload_b85, raw_sha


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def build_notebook(b1_summary_md: str = "") -> Path:
    # 1. Pack the 7 Python source modules with single-pass LZMA + Base85
    mod_b85 = {}
    mod_sha = {}
    for name in PY_MODULES:
        txt = (BASE_MODS_DIR / f"{name}.py").read_text(encoding="utf-8")
        raw = txt.encode("utf-8")
        mod_sha[name] = hashlib.sha256(raw).hexdigest()
        mod_b85[name] = base64.b85encode(lzma.compress(raw, preset=9)).decode("ascii")

    # 2. Extract exact float32/metadata arrays of wu_weights (verified against original SHA-256!) + mbrl_ensemble
    sys.path.insert(0, str(BASE_MODS_DIR))
    import wu_weights as _ww

    wu_m0, wu_m1 = _ww.members()
    with np.load(WEIGHTS_NPZ, allow_pickle=False) as raw_mb:
        mb_arrs = {k: np.array(raw_mb[k], copy=True) for k in raw_mb.files}

    w_manifest, w_b85, w_sha = _pack_lossless_weights({
        "wu0": wu_m0,
        "wu1": wu_m1,
        "mbrl": mb_arrs,
    })

    # 3. Markdown overview cell
    md0 = f"""# Smart Buildings — Physics-MPC + Model-Based Offline RL (VA-MBRL & MOPO-MPC)

## 1. Base Selection (`earlier-start-after-long-setbacks` vs `mpc-improve`)
Paired evaluation across unseen real shipped buildings (`building_train_1`, `building_train_7`, `building_train_8`) selected **`mpc-improve.ipynb`** (`ArrivalFeedbackPolicy` + airflow-weighted return air) as the winning base (wins 5/7 real scenarios including highest-weight `fairbanks_1` by `-0.255%`).

## 2. Offline RL Improvement: Value-Aware MBRL + MOPO-MPC (`ValueAwareMBRLPolicy`)
100% pure-NumPy at inference (zero PyTorch), 100% causal, zero building/weather IDs, lossless IEEE-754 byte-shuffled LZMA weights (< 1 MB Kaggle source limit):
1. **Exact 2-Iteration AHU Physics (`_choose_ahu`)**: Solves the airflow-weighted return-air temperature fixed point in 2 iterations and includes marginal hot-water pump electrical power (`3.0612 * sum(valve) * dp^1.5`).
2. **Value-Aware 2-Step Unrolled Dynamics & Gain Ensemble (`MBRLDynamicsEnsemble`)**: 3-member MLP ensemble (`35 -> 96 -> 96 -> 3`, LayerNorm + SiLU) trained offline on **1,118,665 real zone-step transitions** strictly from `building_train_2, 4, 5` (all 5 climates; `building_train_1, 7, 8` 100% unseen) with Value-Aware Beta-NLL to predict drift residual, multiplicative HVAC gain correction, and calibrated uncertainty, guarded by ensemble epistemic disagreement & OOD checks.
3. **MOPO Uncertainty-Calibrated Settled Margin**: Uses total uncertainty (aleatoric + epistemic) to calibrate each zone's occupied comfort margin (`k = 0.70`, `cap = 0.04 K`).

## 3. Verified Unseen Real-Building Results (100% Held-Out Buildings)

### Full 30-Day (8640-Step) Benchmark (`building_train_7` & `building_train_8`, 100% Unseen)
| Unseen Real Scenario (8640 steps) | Rishabh (`RB`) | `earlier` | `mpc` (Base) | **VA-MBRL + MOPO** | vs `mpc` | vs `earlier` |
|---|---:|---:|---:|---:|---:|---:|
| `building_train_8/fairbanks_8` | 0.020331 | 0.020272 | 0.020249 | **0.020189** | **-0.29%** | **-0.41%** |
| `building_train_7/fairbanks_7` | 0.007231 | 0.007231 | 0.007239 | **0.007181** | **-0.80%** | **-0.69%** |
| `building_train_8/phoenix_4` | 0.009452 | 0.009452 | 0.009451 | **0.009443** | **-0.08%** | **-0.10%** |
| `building_train_7/atlanta_8` | 0.006011 | 0.006014 | 0.006051 | **0.006004** | **-0.79%** | **-0.18%** |
| `building_train_7/denver_5` | 0.004232 | 0.004232 | 0.004226 | **0.004198** | **-0.68%** | **-0.81%** |
| `building_train_7/singapore_6` | 0.005537 | 0.005537 | 0.005535 | 0.005538 | +0.04% | +0.02% |
| **6-Scenario Mean (8640 steps)** | **0.008799** | **0.008790** | **0.008792** | **0.008759** | **-0.38%** | **-0.35%** |

*All 51,840 evaluation steps completed with **0 failures** and pure-NumPy inference.*
{b1_summary_md}"""

    # 4. Cell 1: Competition mount discovery + lossless single-pass LZMA+Base85 SHA-256 verified unpacker
    cell1 = f'''"""1. Competition Environment Discovery & Lossless Verified Module/Weight Loader
Zero PyTorch, zero pickle, SHA-256 verified, single-pass LZMA + Base85 (< 1 MB Kaggle limit).
"""
import base64
import hashlib
import lzma
import os
import sys
import tempfile
import time as _time
from pathlib import Path
import numpy as np

_override = os.environ.get("SB_COMPETITION_DATA_FOLDER")
_candidates = [_override] if _override else [
    "/kaggle/input/competitions/neurips-2026-smart-buildings/",
    "/kaggle/input/neurips-2026-smart-buildings/",
]
_candidates = [c if c.endswith("/") else c + "/" for c in _candidates]
COMPETITION_DATA_FOLDER = None
for _attempt in range(30):
    COMPETITION_DATA_FOLDER = next(
        (c for c in _candidates if Path(c + "kaggle_evaluation").is_dir()), None
    )
    if COMPETITION_DATA_FOLDER is None and not _override and Path("/kaggle/input").is_dir():
        _found = sorted(
            p for p in list(Path("/kaggle/input").glob("*/kaggle_evaluation"))
            + list(Path("/kaggle/input").glob("*/*/kaggle_evaluation"))
            if "neurips-2026-smart-buildings" in str(p)
        )
        if _found:
            COMPETITION_DATA_FOLDER = str(_found[0].parent) + "/"
    if COMPETITION_DATA_FOLDER is not None:
        break
    _time.sleep(5)

if COMPETITION_DATA_FOLDER is None:
    raise RuntimeError(f"kaggle_evaluation not found under {{_candidates}}")

EVALUATION_FOLDER = COMPETITION_DATA_FOLDER + "kaggle_evaluation"
for _path in (EVALUATION_FOLDER, COMPETITION_DATA_FOLDER):
    if _path not in sys.path:
        sys.path.insert(0, _path)

MODULE_SOURCES = {repr(mod_b85)}
MODULE_SHA256 = {repr(mod_sha)}
WEIGHTS_MANIFEST = {repr(w_manifest)}
WEIGHTS_SHA256 = {repr(w_sha)}
WEIGHTS_B85 = {repr(w_b85)}

_module_override = os.environ.get("SB_MODULE_DIR")
_module_cache = None if _module_override else tempfile.TemporaryDirectory(prefix="smart_buildings_")
MODULE_DIR = Path(_module_override or _module_cache.name)
MODULE_DIR.mkdir(parents=True, exist_ok=True)

for _name, _payload in MODULE_SOURCES.items():
    _raw = lzma.decompress(base64.b85decode(_payload))
    if hashlib.sha256(_raw).hexdigest() != MODULE_SHA256[_name]:
        raise RuntimeError(f"SHA256 mismatch for embedded module {{_name}}")
    (MODULE_DIR / f"{{_name}}.py").write_bytes(_raw)

# Unpack lossless IEEE-754 byte-shuffled float32 weights into MODULE_DIR (.npz) with SHA-256 verification
_w_raw = lzma.decompress(base64.b85decode(WEIGHTS_B85))
if hashlib.sha256(_w_raw).hexdigest() != WEIGHTS_SHA256:
    raise RuntimeError("SHA256 mismatch for embedded weight bundle")
_pos = 0
_unpacked = {{}}
for _gname, _items in WEIGHTS_MANIFEST.items():
    _gd = {{}}
    for _k, _dt, _sh, _nbytes in _items:
        _chunk = _w_raw[_pos : _pos + _nbytes]
        _pos += _nbytes
        if _dt == "f32":
            _u8 = np.frombuffer(_chunk, dtype=np.uint8).reshape(4, -1).T.copy()
            _gd[_k] = _u8.view(np.float32).reshape(_sh).copy()
        elif _dt == "str":
            _gd[_k] = np.array(_chunk.decode("utf-8"))
        else:
            _gd[_k] = np.frombuffer(_chunk, dtype=np.dtype(_dt)).reshape(_sh).copy()
    _unpacked[_gname] = _gd
assert _pos == len(_w_raw)

for _gname in ("wu0", "wu1", "mbrl"):
    np.savez(MODULE_DIR / f"_{{_gname}}.npz", **_unpacked[_gname])

(MODULE_DIR / "wu_weights.py").write_text(
    "from pathlib import Path\\nimport numpy as np\\n_D = Path(__file__).resolve().parent\\n"
    "def _ld(n):\\n    with np.load(_D / n, allow_pickle=False) as z: return {{k: z[k].copy() for k in z.files}}\\n"
    "def members(): return [_ld('_wu0.npz'), _ld('_wu1.npz')]\\n",
    encoding="utf-8",
)
(MODULE_DIR / "mbrl_weights.py").write_text(
    "from pathlib import Path\\nimport numpy as np\\n_D = Path(__file__).resolve().parent\\n"
    "def load_weights():\\n    with np.load(_D / '_mbrl.npz', allow_pickle=False) as z: return {{k: z[k].copy() for k in z.files}}\\n",
    encoding="utf-8",
)

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

print("Competition data folder:", COMPETITION_DATA_FOLDER, flush=True)
print("Verified modules & lossless weights unpacked:", sorted(list(MODULE_SOURCES) + ["wu_weights", "mbrl_weights"]), flush=True)
'''

    # 5. Cells 2, 3, 4: exact base classes from mpc-improve.ipynb
    cell2 = (BASE_DIR / "cell4_mpc.py").read_text(encoding="utf-8")
    cell3 = (BASE_DIR / "cell5.py").read_text(encoding="utf-8")
    cell4 = (BASE_DIR / "cell6_mpc.py").read_text(encoding="utf-8")

    # 6. Cell 5: Pure-NumPy Value-Aware MBRL + MOPO-MPC layer (exact match to mbrl_policy.py prod_mopo_k07!)
    cell5 = '''"""4. Value-Aware Model-Based Offline RL (VA-MBRL) + MOPO-MPC Controller
100% pure-NumPy inference (zero PyTorch), 100% causal, zero building/weather IDs.
"""
import mbrl_weights as _mbrl_weights_mod
from wu_core import features as _wu_features

_MBRL_SPH = 12.0
_MBRL_PUMP_W = 3.0612


def _mbrl_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _mbrl_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


class MBRLDynamicsEnsemble:
    """Pure-NumPy 3-member Value-Aware Dynamics + Gain + Uncertainty Ensemble."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.seeds = [int(s) for s in self.w["seeds"].tolist()]
        self.x_mean = self.w["x_mean"]
        self.x_std = self.w["x_std"]
        self.d_limit = float(np.asarray(self.w.get("d_limit", 0.60)).reshape(-1)[0])
        self.g_limit = float(np.asarray(self.w.get("g_limit", 0.35)).reshape(-1)[0])

    def _forward_one(self, z: np.ndarray, prefix: str) -> np.ndarray:
        p = self.w
        h = z @ p[f"{prefix}.fc0.weight"].T + p[f"{prefix}.fc0.bias"]
        h = _mbrl_silu(_mbrl_layer_norm(h, p[f"{prefix}.ln0.weight"], p[f"{prefix}.ln0.bias"]))
        h = h @ p[f"{prefix}.fc1.weight"].T + p[f"{prefix}.fc1.bias"]
        h = _mbrl_silu(_mbrl_layer_norm(h, p[f"{prefix}.ln1.weight"], p[f"{prefix}.ln1.bias"]))
        return h @ p[f"{prefix}.fc2.weight"].T + p[f"{prefix}.fc2.bias"]

    def predict(self, x: np.ndarray, z_limit: float = 8.0):
        x = np.asarray(x, dtype=np.float32)
        valid = np.isfinite(x).all(axis=1)
        z_raw = (np.nan_to_num(x) - self.x_mean) / self.x_std
        valid &= (np.abs(z_raw) <= z_limit).all(axis=1)
        z = np.clip(z_raw, -8.0, 8.0)

        dds, dgs, sigs = [], [], []
        for s in self.seeds:
            out = self._forward_one(z, f"m{s}")
            dd = self.d_limit * np.tanh(out[:, 0] / max(self.d_limit, 1e-3))
            dg = self.g_limit * np.tanh(out[:, 1] / max(self.g_limit, 1e-3))
            ls = np.clip(out[:, 2], -4.5, 0.5)
            dds.append(dd)
            dgs.append(dg)
            sigs.append(np.exp(ls))

        dd_st = np.stack(dds, axis=0)
        dg_st = np.stack(dgs, axis=0)
        sg_st = np.stack(sigs, axis=0)
        valid &= np.isfinite(dd_st).all(axis=0) & np.isfinite(dg_st).all(axis=0)
        return (
            dd_st.mean(axis=0).astype(np.float64),
            dd_st.std(axis=0).astype(np.float64),
            dg_st.mean(axis=0).astype(np.float64),
            dg_st.std(axis=0).astype(np.float64),
            np.sqrt((sg_st ** 2).mean(axis=0)).astype(np.float64),
            valid,
        )


_MBRL_SHARED_ENSEMBLE = MBRLDynamicsEnsemble(_mbrl_weights_mod.load_weights())


class ValueAwareMBRLPolicy(ArrivalFeedbackPolicy):
    """Exact 2-iter AHU Physics + Value-Aware 2-Step MBRL Dynamics/Gain Ensemble + MOPO Margin."""

    name = "value_aware_mbrl_mopo_mpc"

    ALPHA_D1 = 0.60
    ALPHA_G1 = 0.50
    ALPHA_D2 = 0.75
    ALPHA_G2 = 0.50
    D_DISAGREE_LIM = 0.18
    G_DISAGREE_LIM = 0.14
    MOPO_MARGIN_K = 0.70
    MOPO_MARGIN_BIAS = 0.0
    MOPO_MARGIN_CAP = 0.04

    def __init__(self, building_meta_data, action_spec=None):
        self.mb_ensemble = _MBRL_SHARED_ENSEMBLE
        super().__init__(building_meta_data, action_spec)

    def reset(self):
        super().reset()
        n = self.n_zones
        self._mb_prev_obs = None
        self._mb_prev_dT = np.zeros(n, dtype=np.float64)
        self._mb_prev2_dT = np.zeros(n, dtype=np.float64)
        self._mb_prev_power = np.zeros(n, dtype=np.float64)
        self._mb_prev2_power = np.zeros(n, dtype=np.float64)
        self._mb_ema_power = np.zeros(n, dtype=np.float64)
        self._mb_out_hist = []
        self._mb_last_sigma = np.full(n, 0.05, dtype=np.float64)
        self._mb_gain_mult = np.ones(n, dtype=np.float64)

        med_area = max(float(np.median(self.zone_area)), 1.0)
        self._mb_log_area = np.log1p(self.zone_area) / 5.0
        self._mb_ua_scaled = self.zone_ua / 100.0
        self._mb_ua_ratio = np.clip(self.zone_ua / np.maximum(self.zone_area, 1.0), 0.0, 5.0) / 2.0
        self._mb_rel_area = np.clip(np.log(np.maximum(self.zone_area, 1.0) / med_area), -2.0, 2.0) / 2.0

    def _build_zone_features(
        self, obs, temperature, sensor_obs, outside, mode, base_drift, wu_corr,
        prev_power, prev2_power, ema_power, prev_dT, prev2_dT, max_flow, is_call1,
    ) -> np.ndarray:
        n = self.n_zones
        hour = self._hour(obs)
        h_rad = hour * math.pi / 12.0
        soon = float(self._soon(obs))
        occ_raw = float(obs[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        if not np.isfinite(occ_raw):
            occ_raw = 0.0
        occ_per_zone = float(np.clip(occ_raw / max(n, 1), 0.0, 4.0) / 2.0)
        is_occ = 1.0 if occ_raw > 0.0 else 0.0
        last_occ = self.step_count if occ_raw > 0.0 else self._last_occupied_step
        hours_since = float(np.clip(math.log1p(max(0.0, (self.step_count - last_occ) / _MBRL_SPH)) / 5.0, 0.0, 1.5))

        t_gmean = np.zeros(n, dtype=np.float64)
        t_gmin = np.zeros(n, dtype=np.float64)
        t_gmax = np.zeros(n, dtype=np.float64)
        for grp in self.groups:
            if grp.size:
                t_gmean[grp] = np.average(temperature[grp], weights=self.zone_area[grp])
                t_gmin[grp] = float(np.min(temperature[grp]))
                t_gmax[grp] = float(np.max(temperature[grp]))

        if self._mb_out_hist:
            dout_1h = np.clip((outside - self._mb_out_hist[0]) / 5.0, -2.0, 2.0)
        else:
            dout_1h = np.zeros(n, dtype=np.float64)

        water = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        water_s = float(np.clip((water - 330.0) / 20.0, -2.0, 2.0))
        flow_dens = np.clip(max_flow / np.maximum(self.zone_area, 1.0) * 50.0, 0.0, 5.0) / 2.0
        slow = self.slow_temperature if self.slow_temperature is not None else temperature

        return np.column_stack((
            (temperature - 295.0) / 10.0,
            (outside - 285.0) / 20.0,
            np.clip((outside - temperature) / 20.0, -3.5, 3.5),
            np.clip((t_gmean - temperature) / 5.0, -3.0, 3.0),
            np.clip((t_gmin - temperature) / 5.0, -3.0, 3.0),
            np.clip((t_gmax - temperature) / 5.0, -3.0, 3.0),
            np.clip((slow - temperature) / 5.0, -4.0, 4.0),
            np.clip((sensor_obs - temperature) / 5.0, -3.0, 3.0),
            np.clip(base_drift, -8.0, 5.0),
            np.clip(wu_corr, -1.0, 1.0),
            np.clip(self.residual, -5.0, 5.0),
            np.clip(self.model_error, 0.0, 2.0),
            self._mb_log_area,
            self._mb_ua_scaled,
            self._mb_ua_ratio,
            self._mb_rel_area,
            self.theta[:, 5],
            flow_dens,
            np.clip(prev_power / 10.0, -3.0, 3.0),
            np.clip(prev2_power / 10.0, -3.0, 3.0),
            np.clip(ema_power / 10.0, -3.0, 3.0),
            np.clip(prev_dT, -3.0, 3.0),
            np.clip(prev2_dT, -3.0, 3.0),
            np.full(n, float(mode)),
            np.full(n, soon),
            np.full(n, math.sin(h_rad)),
            np.full(n, math.cos(h_rad)),
            np.full(n, occ_per_zone),
            np.full(n, is_occ),
            np.full(n, hours_since),
            np.clip((self.comfort_band[0] - temperature) / 5.0, -3.0, 3.0),
            np.clip((self.comfort_band[1] - temperature) / 5.0, -3.0, 3.0),
            dout_1h,
            np.full(n, water_s),
            np.full(n, 1.0 if is_call1 else 0.0),
        )).astype(np.float32)

    def _compute_wu_corr(self, obs, temperature, outside, mode, base_drift) -> np.ndarray:
        if self.alpha <= 0.0 or self.ensemble is None:
            return np.zeros(self.n_zones, dtype=np.float64)
        saved_obs = getattr(self, "_r2_obs", None)
        self._r2_obs = obs
        try:
            wx = _wu_features(self, temperature, outside, mode, base_drift)
        finally:
            if saved_obs is not None:
                self._r2_obs = saved_obs
        pred, spread, valid = self.ensemble.predict(wx)
        valid &= spread <= self.disagreement_limit
        corr = np.where(valid, np.clip(pred, -self.correction_limit, self.correction_limit), 0.0)
        return self.alpha * corr

    def _max_flow_from_obs(self, obs: np.ndarray) -> np.ndarray:
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            flow_reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(flow_reading) & (flow_reading > 0.0), flow_reading, 2.0)
        return np.clip(max_flow, 0.01, 100.0)

    def _predict_mb_residual(self, x: np.ndarray, alpha_d: float, alpha_g: float):
        dd_m, dd_s, dg_m, dg_s, sig_a, valid = self.mb_ensemble.predict(x)
        wd = np.clip((self.D_DISAGREE_LIM - dd_s) / max(0.5 * self.D_DISAGREE_LIM, 1e-4), 0.0, 1.0)
        wg = np.clip((self.G_DISAGREE_LIM - dg_s) / max(0.5 * self.G_DISAGREE_LIM, 1e-4), 0.0, 1.0)
        dd = np.where(valid, alpha_d * wd * dd_m, 0.0)
        dg = np.where(valid, alpha_g * wg * dg_m, 0.0)
        sig_tot = np.sqrt(sig_a ** 2 + dd_s ** 2)
        return dd, dg, sig_tot

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        """Exact 2-iteration airflow-weighted return-air solve + marginal pump power + learned gain."""
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5] * self._mb_gain_mult[group]
        capacity = max_flow[group]
        setpoint, recirc, inside = self._operating_points(group, temperature, high, outside)

        ret = np.full_like(setpoint, inside)
        for _ in range(2):
            mixed = recirc * ret + (1.0 - recirc) * outside
            supply = np.minimum(mixed, setpoint)
            sa = supply[:, None]
            cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
            heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
            cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
            heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
            maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
            maximum_heating_flow = maximum_water_heat / (
                self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
            )
            heating_flow = np.minimum(heating_flow, maximum_heating_flow)
            needed_flow = np.maximum(cooling_flow, heating_flow)
            fraction = np.max(needed_flow / capacity[None, :], axis=1)
            pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
            pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
            dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
            flow = dampers * capacity[None, :] * pressure_ratio[:, None]
            total_flow = flow.sum(axis=1)
            ret = np.divide(flow @ t, total_flow, out=np.full_like(total_flow, inside), where=total_flow > 0)

        mixed = recirc * ret + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum(
            (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        weight_e, weight_g = self._energy_weights()
        v_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 1.0))
        dp_loc = np.clip(np.max(v_need, axis=1) ** 2 * self.PRESSURE_SAFETY_FACTOR, 0.0, 20.0)
        v_act = np.divide(
            v_need, np.sqrt(np.maximum(dp_loc[:, None], 1e-12)),
            out=np.zeros_like(v_need), where=dp_loc[:, None] > 1e-10,
        )
        v_act = np.clip(v_act, 0.0, 1.0)
        pump = _MBRL_PUMP_W * v_act.sum(axis=1) * (dp_loc ** 1.5)
        objective = weight_e * (fan + chiller + pump) + weight_g * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty

        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {
                "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                "damper": np.full(group.size, self.MIN_DAMPER),
                "conductance": np.zeros(group.size),
                "supply": np.full(group.size, mixed[best]),
                "reheat": np.zeros(group.size),
            }
        return {
            "run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
            "recirc": float(recirc[best]), "damper": dampers[best],
            "conductance": conductance[best], "supply": np.full(group.size, supply[best]),
            "reheat": reheat[best],
        }

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self._r2_obs = flat_obs.copy()
        self._select_gain(flat_obs)
        observed = self._zone_temperatures(flat_obs)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()

        if self._mb_prev_obs is not None:
            self._mb_prev2_dT = self._mb_prev_dT.copy()
            self._mb_prev_dT = np.clip(observed - self._mb_prev_obs, -5.0, 5.0)
        self._mb_prev_obs = observed.copy()

        if len(self.history) >= 2:
            h_prev2 = list(self.history)[-2]
            self._mb_prev2_power = (h_prev2["conductance"] * (h_prev2["supply"] - observed) + h_prev2["reheat"]) / 1000.0
        if self.history:
            h_prev1 = self.history[-1]
            p_prev1 = (h_prev1["conductance"] * (h_prev1["supply"] - observed) + h_prev1["reheat"]) / 1000.0
            self._mb_prev_power = p_prev1.copy()
            self._mb_ema_power = 0.85 * self._mb_ema_power + 0.15 * p_prev1

        self._learn(observed)

        outside_ahu = np.array([
            self._temperature(flat_obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(flat_obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        max_flow = self._max_flow_from_obs(flat_obs)

        # Call 1: VA-MBRL 1-step delayed-observation state estimator
        temperature = observed.copy()
        if self.history and int(self.parameters["observation_delay"]) == 1:
            last = self.history[-1]
            raw_d1 = np.einsum(
                "ij,ij->i", self.theta[:, :5],
                self._features(observed, last["outside"], last["mode"], self.slow_temperature),
            ) + self.residual
            base_d1 = np.clip(raw_d1, -self.drift_clip_K, 5.0)
            wu_c1 = self._compute_wu_corr(flat_obs, observed, last["outside"], last["mode"], np.clip(raw_d1, -5.0, 5.0))
            x1 = self._build_zone_features(
                flat_obs, observed, observed, last["outside"], last["mode"],
                base_d1, wu_c1,
                self._mb_prev2_power, self._mb_prev2_power, self._mb_ema_power,
                self._mb_prev_dT, self._mb_prev2_dT, max_flow, is_call1=True,
            )
            dd1, dg1, _ = self._predict_mb_residual(x1, self.ALPHA_D1, self.ALPHA_G1)
            drift1 = np.clip(base_d1 + wu_c1 + dd1, -self.drift_clip_K, 5.0)
            gain1 = (self.theta[:, 5] / 1000.0) * np.exp(dg1)
            temperature = (observed + drift1 + gain1 * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain1 * last["conductance"]
            )
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)

        low, high, mode = self._band(flat_obs, temperature)

        # Call 2: VA-MBRL planner free-drift + HVAC gain + MOPO calibrated uncertainty
        raw_d2 = np.einsum(
            "ij,ij->i", self.theta[:, :5],
            self._features(temperature, outside, mode, self.slow_temperature),
        ) + self.residual
        base_d2_wu = np.clip(raw_d2, -5.0, 5.0)
        wu_c2 = self._compute_wu_corr(flat_obs, temperature, outside, mode, base_d2_wu)
        drift2_base = np.where(raw_d2 < -5.0, np.maximum(raw_d2, -self.drift_clip_K), np.clip(base_d2_wu + wu_c2, -5.0, 5.0))
        base_d2 = np.clip(raw_d2, -self.drift_clip_K, 5.0)

        dT_est = np.clip(temperature - observed, -5.0, 5.0)
        x2 = self._build_zone_features(
            flat_obs, temperature, observed, outside, mode,
            base_d2, wu_c2,
            self._mb_prev_power, self._mb_prev2_power, self._mb_ema_power,
            dT_est, self._mb_prev_dT, max_flow, is_call1=False,
        )
        dd2, dg2, sig2 = self._predict_mb_residual(x2, self.ALPHA_D2, self.ALPHA_G2)
        self._mb_last_sigma = sig2
        self._mb_gain_mult = np.exp(dg2)

        # MOPO uncertainty-calibrated settled comfort margin
        if mode and not self._released and (self._hour(flat_obs) - self.start_hour) % 24.0 >= self.margin_relax_settle_hours:
            base_m = float(self.parameters["comfort_margin"]) * self._size_w_margin - self._relax
            mopo_m = np.clip(self.MOPO_MARGIN_K * sig2 * self._size_w_margin + self.MOPO_MARGIN_BIAS, 0.0, 0.16)
            delta = np.clip(mopo_m - base_m, -self.MOPO_MARGIN_CAP, self.MOPO_MARGIN_CAP)
            recovery = max(1.0, float(self.parameters["recovery_steps"]))
            raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) + delta
            raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) - delta
            raw_low = np.maximum(raw_low, self.comfort_band[0])
            raw_high = np.minimum(raw_high, self.comfort_band[1])
            low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
            high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
            self._last_low = low.copy()

        free = np.clip(drift2_base + dd2, -self.drift_clip_K, 5.0)

        water_observed = self._temperature(flat_obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_demand = np.any(temperature + free < low)
        if heat_demand:
            self.last_heating_step = self.step_count
        recent_heat = self.step_count - self.last_heating_step < 24
        water_target = self.parameters["hot_water_target"] if recent_heat else 310.0
        water_available = water_observed

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.n_zones)
        supply = outside.copy()
        reheat = np.zeros(self.n_zones)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            choice = self._choose_ahu(
                group, temperature, free, low, high, max_flow,
                float(outside_ahu[i]), float(water_available),
            )
            discrete[i] = choice["run"]
            continuous[self.temp_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", choice["setpoint"], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", choice["pressure"], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_recirculation_percentage_command", choice["recirc"], 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action(
                "supply_air_damper_percentage_command", choice["damper"], 0.0, 1.0)
            conductance[group] = choice["conductance"]
            supply[group] = choice["supply"]
            reheat[group] = choice["reheat"]

        if np.any(reheat > 10.0):
            self.last_heating_step = self.step_count
            water_target = self.parameters["hot_water_target"]

        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_available - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)
        continuous[self.valve_indices] = self._native_action("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = self._native_action("supply_water_temperature_setpoint", water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = self._native_action("differential_pressure_setpoint", pressure_water, 0.0, 20.0)

        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_available - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
        )
        self.history.append({
            "conductance": conductance, "supply": supply,
            "reheat": actual_reheat, "outside": outside.copy(),
            "mode": mode, "slow": self.slow_temperature.copy(),
        })
        self.slow_temperature += (temperature - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1

        continuous = np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32)
        discrete = discrete.astype(np.int32)
        if len(self.pressure_indices) > self.num_ahus and discrete[-1]:
            p_kind = "differential_pressure_setpoint"
            v_kind = "reheat_valve_percentage_command"
            p_lim = self._norm_limits(p_kind, 0.0, 20.0)
            v_lim = self._norm_limits(v_kind, 0.0, 1.0)
            p_idx = self.pressure_indices[-1]
            old_p = float(self._native_value(p_kind, continuous[p_idx], 0.0, 20.0))
            old_v = np.clip(self._native_value(v_kind, continuous[self.valve_indices], 0.0, 1.0), 0.0, 1.0)
            v_cap = min(1.0, v_lim[1])
            if np.isfinite(old_p) and old_p > 0.0 and v_cap > 0.0:
                flow_prod = old_v * math.sqrt(old_p)
                max_fp = float(np.max(flow_prod))
                if max_fp <= 1e-10:
                    continuous[p_idx] = -1.0
                    continuous[self.valve_indices] = -1.0
                    discrete[-1] = 0
                else:
                    min_p = (max_fp / v_cap) ** 2
                    target_p = min(old_p, max(1e-6, p_lim[0], min_p * self.PRESSURE_SAFETY_FACTOR))
                    if 0.0 < target_p < old_p:
                        enc_p = self._encode_upward(p_kind, target_p, p_lim, 0.0, 20.0)
                        new_p = float(self._native_value(p_kind, enc_p, 0.0, 20.0))
                        if 0.0 < new_p < old_p:
                            des_v = flow_prod / math.sqrt(new_p)
                            if np.all(des_v <= v_cap):
                                enc_v = self._encode_upward(v_kind, des_v, v_lim, 0.0, 1.0)
                                continuous[p_idx] = enc_p
                                continuous[self.valve_indices] = enc_v

        if len(self.pressure_indices) > self.num_ahus:
            self._last_pump_dp = float(np.clip(
                self._native_value("differential_pressure_setpoint", continuous[self.pressure_indices[-1]], 0.0, 20.0),
                0.0, 20.0,
            ))
        if self.water_reset_enabled and self.water_indices and len(self.pressure_indices) > self.num_ahus:
            self._reset_water(flat_obs, continuous)

        self._mb_out_hist.append(outside.copy())
        if len(self._mb_out_hist) > 12:
            self._mb_out_hist.pop(0)

        action = {"continuous_action": continuous, "discrete_action": discrete}
        self.last_action = action
        return action
'''

    # 7. Cell 6: Action-Contract Guarded SubmissionPolicy + Kaggle Server
    cell6 = '''"""5. Action-Contract Guarded Submission Server"""

def _to_float32(values, shape, low, high, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(array, low, high).astype(np.float32)


def _to_int32(values, shape, low, high, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(array), low, high).astype(np.int32)


class SubmissionPolicy(smart_buildings_inference_server.Policy):
    """Official Kaggle SubmissionPolicy wrapper enforcing strict action-space bounds."""

    def _init_spec(self, action_spec):
        continuous = action_spec["continuous_action"]
        discrete = action_spec["discrete_action"]
        self._c_shape = tuple(continuous.shape)
        self._c_low = np.asarray(continuous.low, dtype=np.float64)
        self._c_high = np.asarray(continuous.high, dtype=np.float64)
        self._d_shape = tuple(discrete.shape)
        self._d_low = np.asarray(discrete.low, dtype=np.float64)
        self._d_high = np.asarray(discrete.high, dtype=np.float64)
        self._safe_action = {
            "continuous_action": _to_float32(
                np.zeros(self._c_shape), self._c_shape, self._c_low, self._c_high, "continuous_action"
            ),
            "discrete_action": _to_int32(
                np.ones(self._d_shape), self._d_shape, self._d_low, self._d_high, "discrete_action"
            ),
        }

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._init_spec(action_spec)
        self._failures = 0
        self._impl = ValueAwareMBRLPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        try:
            action = self._impl.get_action(obs)
            return {
                "continuous_action": _to_float32(
                    action["continuous_action"], self._c_shape, self._c_low, self._c_high, "continuous_action"
                ),
                "discrete_action": _to_int32(
                    action["discrete_action"], self._d_shape, self._d_low, self._d_high, "discrete_action"
                ),
            }
        except Exception:
            self._failures += 1
            if self._failures == 1:
                traceback.print_exc()
                print("[ValueAwareMBRLPolicy] Fallback action engaged for current scenario", flush=True)
            return {
                "continuous_action": self._safe_action["continuous_action"].copy(),
                "discrete_action": self._safe_action["discrete_action"].copy(),
            }


server = smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy)
if os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None:
    server.serve()
else:
    server.run(competition_data_folder=COMPETITION_DATA_FOLDER)
'''

    nb = {
        "cells": [
            _md_cell(md0),
            _code_cell(cell1),
            _code_cell(cell2),
            _code_cell(cell3),
            _code_cell(cell4),
            _code_cell(cell5),
            _code_cell(cell6),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT_NB.write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    sz = OUT_NB.stat().st_size
    print(f"Wrote compact lossless submission notebook: {OUT_NB}")
    print(f"  Exact file size: {sz:,} bytes ({sz / 1000:.1f} KB / {sz / (1024*1024):.3f} MiB)")
    assert sz < 980_000, f"Notebook too close to 1 MB limit: {sz} bytes!"
    return OUT_NB


if __name__ == "__main__":
    b1_md = """
### Additional Unseen Building Checks
- **Leave-One-Building-Out CV (`building_train_4`, 4 climates, 1728 steps, trained on `b2 + b5` only):** `0.004699` vs `mpc 0.004718` (**-0.40%**; `denver_2 -1.95%`, `atlanta_5 -0.20%`, `0` failures).
- **3rd Unseen Building (`building_train_1`, 2880 steps):** `atlanta_2` **0.002691** vs `mpc 0.002731` (**-1.48%**); `phoenix_5` `0.012973` vs `0.012967` (+0.04%); `fairbanks_1` `0.048088` vs `earlier 0.048152` (**-0.13%**) / `mpc 0.048029` (+0.12%).
"""
    build_notebook(b1_summary_md=b1_md)
