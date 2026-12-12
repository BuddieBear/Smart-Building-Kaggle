# Học 5 mảnh của CD_Super (V2CD_SuperV3, Kaggle 0.00923)

## Câu lệnh dán cho LLM (dán nguyên phần này cùng cả file)

> Mình là sinh viên năm 2, đang chuẩn bị thi vấn đáp môn Học máy cho bài tập lớn Kaggle "NeurIPS 2026 Smart Buildings": điều khiển HVAC (sưởi/làm mát/thông gió) của một tòa nhà mô phỏng, bước 5 phút, mỗi tập 30 ngày. Điểm = chi phí điện + gas + "productivity regret" (người trong phòng bị nóng/lạnh), càng thấp càng tốt. Bộ điều khiển của nhóm KHÔNG phải mạng nơ-ron, mà là bộ điều khiển vật lý: mỗi nhóm phòng có mô hình nhiệt đơn giản, tham số (gain, coupling…) được ước lượng online bằng RLS khi chạy, rồi chọn lệnh bằng cách giải tối ưu trên lưới. Bộ điều khiển không nhìn thấy số người trực tiếp, nên phải đoán phòng có người hay không qua tín hiệu nhiệt.
>
> Bản tốt nhất `V2CD_SuperV3` = bản nền `TripleCombinedV2Safe` + 5 mảnh (mixin) bên dưới. Với TỪNG mảnh, hãy giải thích bằng tiếng Việt dễ hiểu:
> 1. Mảnh này giải quyết vấn đề gì của bản nền (chuyện gì xảy ra nếu không có nó)?
> 2. Nó làm thế nào, mô tả bằng lời như kể cho người không đọc code (dữ liệu vào là gì, quyết định ra là gì, vài con số ngưỡng quan trọng và ý nghĩa)?
> 3. Vì sao nó làm điểm tốt hơn: tiết kiệm điện/gas ở đâu, hay giảm người bị nóng/lạnh ở đâu? Nó có thể gây hại trong trường hợp nào?
> 4. Một câu hỏi thầy có thể hỏi về mảnh này, kèm câu trả lời ngắn.
>
> Cuối cùng, tóm tắt cả 5 mảnh trong một bảng: tên | một câu mô tả | khí hậu/tình huống nó có tác dụng nhất. Đừng bịa chi tiết không có trong code; chỗ nào không chắc thì nói là không chắc.

## Việc của bạn sau khi LLM trả lời

Đọc xong, **tự viết 2–3 câu cho mỗi mảnh bằng lời của bạn** (không chép), rồi gửi lại để sửa. Sáng mai, kết quả ablation sẽ cho biết bỏ mỗi mảnh thì điểm tệ đi bao nhiêu; ghép hai thứ lại thành mục "Ablation" trong báo cáo.

Code bên dưới lấy từ `5. Experiment/dispatch_experiments/cold_shoulder_experiments.py`, nhánh `Dung-PC` (commit 12443b0).


## Mảnh 1. FlowResetIdleFix

Các class (class sau kế thừa class trước): FlowResetIdleFixMixin

```python
class FlowResetIdleFixMixin:
    """Pure-physics FlowPreservingReset fix: when lowering static pressure from old -> new,
    preserve airflow ONLY on actively conditioning zones (damper > DAMPER_FLOOR + 1e-6);
    keep idle/empty zones pinned at DAMPER_FLOOR = 0.10 so they don't ingest extra outdoor air!"""

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if plan["run"] == 0 or plan["pressure"] <= self.PRESSURE_FLOOR:
            return plan
        # Check if AirflowArrival already reduced pressure and inflated idle dampers
        # Re-evaluate idle zones: any zone with coil == 0 and floating already inside [low, high]
        # should stay at DAMPER_FLOOR!
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        idle_z = (plan["coil"] <= 1e-6) & (floating >= low) & (floating <= high)
        if np.any(idle_z) and np.any(plan["damper"][idle_z] > self.DAMPER_FLOOR + 1e-4):
            full_p = self.AIR_WK * max_flow * math.sqrt(plan["pressure"] / self.DESIGN_PRESSURE)
            plan["damper"] = np.where(idle_z, self.DAMPER_FLOOR, plan["damper"])
            plan["conductance"] = plan["damper"] * full_p
        return plan

```


## Mảnh 2. LearnedDeparture (đoán phòng hết người)

Các class (class sau kế thừa class trước): LearnedDepAndArrMixin, SafeLearnedDepMixin, SafeLearnedDepCleanCoilMixin

```python
class LearnedDepAndArrMixin:
    """Fuses two orthogonal occupancy expanders (safely bounded inside the 5.0 K linear knee):
    1. Per-room 5-feature RLS LearnedDeparture (adapted from staged_cleandrift.py): catches
       winter/shoulder departures during smooth HVAC transitions -> 3.0 K cold / 4.5 K warm release.
    2. Conservative ArrivalBounds (only requires confirmed departure > 0 & clean morning exclusion)
       -> unlocks partial_cap rooms with 3.0 K cold / 4.5 K warm release!
    """
    EXTRA_COLD_K = 3.0
    EXTRA_WARM_K = 4.5

    def reset(self):
        super().reset()
        self.thermal_coef = np.zeros((self.nz, 5))
        self.thermal_coef[:, 0] = 0.85
        self.thermal_cov = np.tile(np.eye(5)[None, :, :] * 0.1, (self.nz, 1, 1))
        self.thermal_history = []
        self.thermal_errors = np.ones(self.nz)
        self.thermal_samples = []
        self.fused_leaves = np.zeros(self.nz, dtype=int)
        self.thermal_event = None
        self.arrival_upper = np.zeros(self.nz, dtype=int)
        self.arrivals_complete = False

    def _observe(self, reading):
        old = self.seen
        super()._observe(reading)
        self.thermal_event = None
        if old is None or len(self.applied) < 2:
            return
        flow, supply, coil, mode = self.applied[-2][:4]
        air = flow * (supply - reading)
        g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
        velocity = (reading - old) / g_eff
        h = self.thermal_history
        if len(h) == 2 and h[0][3] == h[1][3] == mode:
            v1, air1, coil1, _ = h[1]
            v2, air2, coil2, _ = h[0]
            change = ((air - air1) + (coil - coil1)) / self.PERSON_W
            previous = ((air1 - air2) + (coil1 - coil2)) / self.PERSON_W
            x = np.stack((change, (coil - coil1) / self.PERSON_W, previous,
                          (v1 - v2) / self.PERSON_W, v1 / self.PERSON_W), axis=1)
            actual = (velocity - v1) / self.PERSON_W
            error = actual - np.sum(self.thermal_coef * x, axis=1)
            self.thermal_event = x, error
        self.thermal_history = (h + [(velocity, air, coil.copy(), mode)])[-2:]

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        prior_load = self.cd_q_prev
        original = self.departures.copy()
        super()._sense(obs)
        if self.sense_dead or self.count_1 is None:
            self.arrivals_complete = False
            return
        if self.count_1 == 0 and previous == 0:
            self.fused_leaves.fill(0)
            self.arrival_upper.fill(0)
            self.arrivals_complete = True
            return
        if older is None or previous is None:
            return
        delta = int(round(previous - older))

        # 1. Conservative ArrivalBounds on morning arrivals (delta > 0)
        if delta > 0 and self.arrivals_complete:
            possible = np.ones(self.nz, dtype=bool)
            if (prior_load is not None and self.cd_q_cur is not None and self.cd_mode_cur
                    and len(self.samples) >= self.OCC_MIN_SAMPLES):
                clean = self.cd_has_drift & (~self.cd_disturbed)
                if int(clean.sum()) >= 4:
                    expected = prior_load + np.where(self.cd_has_drift, self.cd_drift, 0.0)
                    raw = (self.cd_q_cur - expected) / (self.PERSON_W * float(np.median(self.samples)))
                    ch = self._ahu_demean_clean(raw, clean)
                    if float(np.median(np.abs(ch[clean]))) < 0.10:
                        plausible = float(np.maximum(0.0, np.rint(ch[clean])).sum())
                        if plausible >= delta:
                            possible &= ~(clean & (np.abs(ch) < 0.25))
            self.arrival_upper += delta * possible
            if int(self.arrival_upper.sum()) < int(round(previous)):
                self.arrivals_complete = False

        # 2. Per-room 5-feature RLS LearnedDeparture
        if self.thermal_event is None:
            return
        x, error = self.thermal_event
        if delta == 0:
            px = np.einsum("zij,zj->zi", self.thermal_cov, x)
            denom = 0.997 + np.sum(x * px, axis=1)
            gain = px / denom[:, None]
            self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
            self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
            peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
            self.thermal_cov /= peak[:, None, None]
            self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
            return
        if not self.cd_mode_cur or self.day_off:
            return
        trusted = (self.thermal_errors < 0.16) & (np.max(np.abs(x[:, :3]), axis=1) < 3.0)
        if int(trusted.sum()) < 4:
            return
        signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
        noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
        ordered = np.sort(signal[trusted])
        if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.0 * noise, 3.0 * ordered[-2]):
            self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
        if delta >= 0:
            return
        parent_credit = np.maximum(0, self.departures - original)
        credit = parent_credit
        if len(self.thermal_samples) >= 5 and noise < 0.12:
            people = signal / float(np.median(self.thermal_samples))
            extra = (trusted & (np.abs(people - 1.0) < 0.18) & (signal > 7.0 * noise)).astype(int)
            union = np.maximum(parent_credit, extra)
            if int(union.sum()) <= -delta:
                credit = union
        self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
            cap = self._capacity()
            extra_rls = (self.fused_leaves >= cap) & (~self.released)
            extra_arr = (self.arrivals_complete & (self.departures > 0)
                         & (self.departures >= self.arrival_upper) & (~self.released))
            extra = extra_rls | extra_arr
            if np.any(extra):
                low = np.where(extra, np.minimum(low, self.comfort[0] - self.EXTRA_COLD_K), low)
                high = np.where(extra, np.maximum(high, self.comfort[1] + self.EXTRA_WARM_K), high)
        return low, high, now, engaged

class SafeLearnedDepMixin(LearnedDepAndArrMixin):
    """Hole-fixed RLS LearnedDeparture (fixing fairbanks_1 room_11 PDH spike):
    - Caps cold extra setback at EXTRA_COLD_K = 1.0 K (3x tighter than 3.0 K -> eliminates
      room_11 3.96 K cold regret spike!) while keeping EXTRA_WARM_K = 4.5 K for cooling/mild wins!
    - Tightens RLS trust gate (thermal_errors < 0.14, |x[:,:3]| < 2.5, signal > 8.0*noise,
      and skips already-released zones so released zones don't pollute RLS!).
    """
    EXTRA_COLD_K = 1.0
    EXTRA_WARM_K = 4.5

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        original = self.departures.copy()
        super(LearnedDepAndArrMixin, self)._sense(obs)
        if self.sense_dead or self.count_1 is None:
            return
        if self.count_1 == 0 and previous == 0:
            self.fused_leaves.fill(0)
            return
        if older is None or previous is None or self.thermal_event is None:
            return
        delta = int(round(previous - older))
        x, error = self.thermal_event
        if delta == 0:
            px = np.einsum("zij,zj->zi", self.thermal_cov, x)
            denom = 0.997 + np.sum(x * px, axis=1)
            gain = px / denom[:, None]
            self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
            self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
            peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
            self.thermal_cov /= peak[:, None, None]
            self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
            return
        if not self.cd_mode_cur or self.day_off:
            return
        unrel = (~self.released) if delta < 0 else np.ones(self.nz, dtype=bool)
        trusted = unrel & (self.thermal_errors < 0.14) & (np.max(np.abs(x[:, :3]), axis=1) < 2.5)
        if int(trusted.sum()) < 4:
            return
        signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
        noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
        ordered = np.sort(signal[trusted])
        if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.5 * noise, 3.0 * ordered[-2]):
            self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
        if delta >= 0:
            return
        parent_credit = np.maximum(0, self.departures - original)
        credit = parent_credit
        if len(self.thermal_samples) >= 5 and noise < 0.10:
            people = signal / float(np.median(self.thermal_samples))
            extra = (trusted & (np.abs(people - 1.0) < 0.16) & (signal > 8.0 * noise)).astype(int)
            union = np.maximum(parent_credit, extra)
            if int(union.sum()) <= -delta:
                credit = union
        self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super(LearnedDepAndArrMixin, self)._targets(obs, estimate, hour, day)
        if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
            cap = self._capacity()
            extra_rls = (self.fused_leaves >= cap) & (~self.released)
            if np.any(extra_rls):
                low = np.where(extra_rls, np.minimum(low, self.comfort[0] - self.EXTRA_COLD_K), low)
                high = np.where(extra_rls, np.maximum(high, self.comfort[1] + self.EXTRA_WARM_K), high)
        return low, high, now, engaged

class SafeLearnedDepCleanCoilMixin(SafeLearnedDepMixin):
    """Fixes winter coil-modulation RLS FPs caught in task-2270 (fairbanks_1 Day 6 14:55 &
    fairbanks_2 Day 3 16:25):
    - Keeps bounded g_eff in RLS (fixes fairbanks_2 PDH 25.97 -> 10!).
    - Excludes active-reheat zones (coil > 50 W or |d_coil| > 15 W) from RLS extra credits,
      preserving 100% of cooling/mild/low-coil RLS wins (denver_5 +4.53%, phoenix_5 +0.45%,
      rand_1457 +3.26%) with ZERO winter reheat false releases!"""

    def reset(self):
        super().reset()
        self._rls_coil_quiet = np.ones(self.nz, dtype=bool)

    def _observe(self, reading):
        super()._observe(reading)
        if len(self.applied) >= 2 and self.thermal_history:
            coil_now = self.applied[-2][2]
            coil_prev = self.thermal_history[-2][2] if len(self.thermal_history) >= 2 else coil_now
            self._rls_coil_quiet = (coil_now <= 50.0) & (coil_prev <= 50.0) & (np.abs(coil_now - coil_prev) <= 15.0)
        else:
            self._rls_coil_quiet = np.zeros(self.nz, dtype=bool)

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        original = self.departures.copy()
        super(LearnedDepAndArrMixin, self)._sense(obs)
        if self.sense_dead or self.count_1 is None:
            return
        if self.count_1 == 0 and previous == 0:
            self.fused_leaves.fill(0)
            return
        if older is None or previous is None or self.thermal_event is None:
            return
        delta = int(round(previous - older))
        x, error = self.thermal_event
        if delta == 0:
            px = np.einsum("zij,zj->zi", self.thermal_cov, x)
            denom = 0.997 + np.sum(x * px, axis=1)
            gain = px / denom[:, None]
            self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
            self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
            peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
            self.thermal_cov /= peak[:, None, None]
            self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
            return
        if not self.cd_mode_cur or self.day_off:
            return
        unrel = (~self.released) if delta < 0 else np.ones(self.nz, dtype=bool)
        trusted = unrel & self._rls_coil_quiet & (self.thermal_errors < 0.14) & (np.max(np.abs(x[:, :3]), axis=1) < 2.5)
        if int(trusted.sum()) < 4:
            return
        signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
        noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
        ordered = np.sort(signal[trusted])
        if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.5 * noise, 3.0 * ordered[-2]):
            self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
        if delta >= 0:
            return
        parent_credit = np.maximum(0, self.departures - original)
        credit = parent_credit
        if len(self.thermal_samples) >= 5 and noise < 0.10:
            people = signal / float(np.median(self.thermal_samples))
            extra = (trusted & (np.abs(people - 1.0) < 0.16) & (signal > 8.0 * noise)).astype(int)
            union = np.maximum(parent_credit, extra)
            if int(union.sum()) <= -delta:
                credit = union
        self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

```


## Mảnh 3. DeepTank (hạ sâu khi trống + bình nước nóng)

Các class (class sau kế thừa class trước): PumpSafeDeepReleaseMixin, DeepTankFullWarmMixin

```python
class PumpSafeDeepReleaseMixin:
    """Hole-fixed deep release + pump-safe 100 MJ boiler tank pre-cooldown:
    - Preserves native OCC_RELEASE_WARM = 10.0 K (fixes phoenix_5 & denver_5 shrinkage bug!).
    - Deepens OCC_RELEASE_COLD to 8.0 K on Strategy-1 exact releases and 4.5 K on Strategy-2
      (safely inside the 5.0 K linear productivity knee!).
    - Pump-safe boiler pre-cooldown (18:35-19:00): drops boiler target toward 310 K ONLY when
      current pump_p < 5.0 bar (harvests free stored tank heat WITHOUT spiking pump electricity!).
    """
    DEEP_COLD_K = 8.0
    SAFE_COLD_K = 4.5
    DEEP_WARM_K = 10.0
    SAFE_WARM_K = 10.0

    def reset(self):
        super().reset()
        self._ps_mins_left = 999.0
        self.cd_rel_highconf = np.zeros(self.nz, dtype=bool)

    def _sense(self, obs):
        rel_before = self.released.copy()
        super()._sense(obs)
        if not np.any(self.released):
            self.cd_rel_highconf[:] = False
        else:
            newly = self.released & (~rel_before)
            if np.any(newly) and getattr(self, "_last_credit_tier", 1) == 1:
                self.cd_rel_highconf |= newly

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._ps_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
        if (now and engaged and self.OCC_ENABLED and not self.sense_dead
                and not self.day_off and self.leaving and self.released.any()):
            gone = self.released
            hc = gone & self.cd_rel_highconf
            lc = gone & (~self.cd_rel_highconf)
            low = np.where(hc, self.comfort[0] - self.DEEP_COLD_K,
                           np.where(lc, self.comfort[0] - self.SAFE_COLD_K, low))
            high = np.where(hc, self.comfort[1] + self.DEEP_WARM_K,
                            np.where(lc, self.comfort[1] + self.SAFE_WARM_K, high))
        return low, high, now, engaged

    def _decide(self, obs):
        action = super()._decide(obs)
        if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
            return action
        if 0.0 < self._ps_mins_left <= 25.0:
            cont = action["continuous_action"]
            pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
            if pump_p < 5.0:
                cont[self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                )
        return action

class DeepTankFullWarmMixin(PumpSafeDeepReleaseMixin):
    """Combines full 100 MJ 18:35-19:00 boiler tank drawdown (verified net winner on fairbanks_1:
    -5.8 gas for only +1.1 kWh elec) with preserved 10.0 K warm release + 8.0K/4.5K cold release."""

    def _decide(self, obs):
        action = super(PumpSafeDeepReleaseMixin, self)._decide(obs)
        if self.water_slot and 0.0 < self._ps_mins_left <= 25.0:
            cont = action["continuous_action"]
            cont[self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
            )
        return action

```


## Mảnh 4. PerAHULead (bật sưởi sớm theo từng AHU)

Các class (class sau kế thừa class trước): PerAHULeadHotMixin, PerAHULeadHotV2Mixin, PerAHULeadHotV3Mixin

```python
class PerAHULeadHotMixin:
    """Clean AHU-level morning pre-heat lead + -15C RecoveryFloor + Hot_LatePreCool
    + Hot_WarmMargin + optional Cold_EarnedMargin + FAST_EMPTY_CONFIRM.
    Fixes PerZoneLead's intra-AHU freezing-air slab-chilling bug (+19.9 kWh elec on fb_1)
    and fixes denver_5's gap==0 zero-need wake bug."""
    COLD_EARNED_MAX = 0.0

    def reset(self):
        super().reset()
        self._ahu_lead = np.ones(max(1, self.na), dtype=float)
        self._ahu_checked = False
        self._was_now_ahu = False
        self._cool_relax = np.zeros(self.nz, dtype=float)
        self._cold_relax = np.zeros(self.nz, dtype=float)
        self.EMPTY_CONFIRM_HOURS = min(1.0, math.ceil(330.0 / max(self.nz, 1)) / 12.0)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and not self._was_now_ahu:
            self._ahu_checked = False
        self._was_now_ahu = now

        if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
            self._ahu_checked = True
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                               estimate[group] - self.comfort[1])))
                if miss > 0.25:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.65, 4.0))
                elif miss <= 0.0:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.96, 0.65, 4.0))

        if now and engaged:
            elapsed = (hour - self.day_start) % 24.0
            if elapsed >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta_w = np.where(hot_breach, -0.04, 0.001)
                max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)
            if self.COLD_EARNED_MAX > 0.0 and elapsed >= 1.0:
                cold_breach = estimate < self.comfort[0]
                delta_c = np.where(cold_breach, -0.04, 0.001)
                rem_c = np.maximum(0.0, low - self.comfort[0] - 0.015)
                max_rel_c = np.minimum(self.COLD_EARNED_MAX, 0.55 * rem_c)
                self._cold_relax = np.clip(self._cold_relax + delta_c, 0.0, max_rel_c)
                low = np.where(low > self.comfort[0],
                               np.maximum(self.comfort[0] + 0.015, low - self._cold_relax),
                               low)

        if not now and engaged:
            orig_low, orig_high = low.copy(), high.copy()
            wait = self._hours_to_start(hour, day)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0
            min_out = float(min(outs)) if outs else 290.0

            if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                if wait > 0.42:
                    return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                return low, high, now, engaged

            comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
            comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            is_long = getattr(self, "_long", False)
            lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
            max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
            base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

            any_ahu_active = False
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                    low[group] = orig_low[group]
                    high[group] = orig_high[group]
                    any_ahu_active = True
                    continue
                gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                estimate[group] - comfort_high[group])))
                if gap_a <= 0.0:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
                    continue
                eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.65, 4.0))
                lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * gap_a) * eff_scale,
                                       self.LEAD_MIN_HOURS, max_h))
                if wait <= lead_a:
                    any_ahu_active = True
                else:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
            if not any_ahu_active:
                return idle_low, idle_high, now, False
        return low, high, now, engaged

class PerAHULeadHotV2Mixin(PerAHULeadHotMixin):
    """Restores CleanDriftRecoveryFloor's verified 0.40 floor & 0.94 decay for AHU-level lead
    (only PerZoneLead needed 0.65/0.96) and keeps standard 1.0 h EMPTY_CONFIRM_HOURS while
    preserving gap_a > 0 guard, -15C RecoveryFloor, Hot_LatePreCool, and Hot_WarmMargin."""

    def reset(self):
        super().reset()
        self.EMPTY_CONFIRM_HOURS = 1.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super(PerAHULeadHotMixin, self)._targets(obs, estimate, hour, day)
        if now and not self._was_now_ahu:
            self._ahu_checked = False
        self._was_now_ahu = now

        if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
            self._ahu_checked = True
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                               estimate[group] - self.comfort[1])))
                if miss > 0.25:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.40, 4.0))
                elif miss <= 0.0:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.94, 0.40, 4.0))

        if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            hot_breach = estimate > self.comfort[1]
            delta_w = np.where(hot_breach, -0.04, 0.001)
            max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
            self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
            high = np.where(high < self.comfort[1],
                            np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                            high)

        if not now and engaged:
            orig_low, orig_high = low.copy(), high.copy()
            wait = self._hours_to_start(hour, day)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0
            min_out = float(min(outs)) if outs else 290.0

            if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                if wait > 0.42:
                    return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                return low, high, now, engaged

            comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
            comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            is_long = getattr(self, "_long", False)
            lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
            max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
            base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

            any_ahu_active = False
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                    low[group] = orig_low[group]
                    high[group] = orig_high[group]
                    any_ahu_active = True
                    continue
                gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                estimate[group] - comfort_high[group])))
                if gap_a <= 0.0:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
                    continue
                eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.40, 4.0))
                lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * gap_a) * eff_scale,
                                       self.LEAD_MIN_HOURS, max_h))
                if wait <= lead_a:
                    any_ahu_active = True
                else:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
            if not any_ahu_active:
                return idle_low, idle_high, now, False
        return low, high, now, engaged

class PerAHULeadHotV3Mixin(PerAHULeadHotV2Mixin):
    """Fixes 05:55 AHU premature shutoff bug caught in task-2270 (k=287/2592 on fairbanks_1,
    k=285/287 on fairbanks_2): only skips zero-gap AHUs when wait > 0.30 h (> 18 min before opening)
    so pre-heated freezing AHUs stay held at comfort_low through 06:00 opening!"""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super(PerAHULeadHotMixin, self)._targets(obs, estimate, hour, day)
        if now and not self._was_now_ahu:
            self._ahu_checked = False
        self._was_now_ahu = now

        if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
            self._ahu_checked = True
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                               estimate[group] - self.comfort[1])))
                if miss > 0.25:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.40, 4.0))
                elif miss <= 0.0:
                    self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.94, 0.40, 4.0))

        if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            hot_breach = estimate > self.comfort[1]
            delta_w = np.where(hot_breach, -0.04, 0.001)
            max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
            self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
            high = np.where(high < self.comfort[1],
                            np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                            high)

        if not now and engaged:
            orig_low, orig_high = low.copy(), high.copy()
            wait = self._hours_to_start(hour, day)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0
            min_out = float(min(outs)) if outs else 290.0

            if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                if wait > 0.42:
                    return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                return low, high, now, engaged

            comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
            comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            is_long = getattr(self, "_long", False)
            lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
            max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
            base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

            any_ahu_active = False
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                    low[group] = orig_low[group]
                    high[group] = orig_high[group]
                    any_ahu_active = True
                    continue
                gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                estimate[group] - comfort_high[group])))
                if wait > 0.30 and gap_a <= 0.0:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
                    continue
                eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.40, 4.0))
                lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * max(gap_a, 0.0)) * eff_scale,
                                       self.LEAD_MIN_HOURS, max_h))
                if wait <= lead_a:
                    any_ahu_active = True
                else:
                    low[group] = idle_low[group]
                    high[group] = idle_high[group]
            if not any_ahu_active:
                return idle_low, idle_high, now, False
        return low, high, now, engaged

```


## Mảnh 5. CleanMax / CleanDrift (đo trôi nhiệt để đoán số người)

Các class (class sau kế thừa class trước): WinterCleanDriftMixin, WinterCleanDriftArrSafeMixin, CleanMaxOccupancyMixin, CleanMaxWideGainMixin

```python
class WinterCleanDriftMixin:
    """Bounded-gain CleanDrift specifically engineered for Cold & Shoulder climates:
    1. Bounded gain = clip(self.gain, 0.80*gain0, 1.8*gain0) in q_phys: prevents large-room
       0.53*gain0 collapse (phoenix_6/fairbanks_2) while still adapting on unseen OOD buildings!
    2. Coil 2nd-difference masking (|d2_coil| > 150 W + coil ON/OFF edge) instead of |d_coil| > 75 W:
       smooth winter reheat ramps are cancelled by cd_drift instead of masking out 85% of rooms!
    3. Keeps strict 75 W d2_h limit (no 200 W denver_5 false-release blow-up).
    4. Conservation-of-people conflict guard + unbiased clean-subset signature calibration (min 3 samples).
    """
    HVAC_D2_LIMIT = 75.0
    COIL_D2_LIMIT = 150.0
    OCC_MIN_SAMPLES = 3
    S2_MAX_MAD = 0.12
    S2_MIN_V = 0.72
    S2_SIGMA = 7.5

    def reset(self):
        super().reset()
        n = self.nz
        self.cd_q_prev = None
        self.cd_h_prev1 = None
        self.cd_h_prev2 = None
        self.cd_coil_prev1 = None
        self.cd_coil_prev2 = None
        self.cd_run_prev = None
        self.cd_mode_prev = None
        self.cd_drift = np.zeros(n)
        self.cd_has_drift = np.zeros(n, dtype=bool)
        self.cd_q_cur = None
        self.cd_disturbed = np.ones(n, dtype=bool)
        self.cd_mode_cur = False

    def _observe(self, reading):
        seen_before = self.seen.copy() if self.seen is not None else None
        super()._observe(reading)
        self.cd_q_cur = None
        self.cd_disturbed = np.ones(self.nz, dtype=bool)
        if seen_before is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
            mode_offset = self.mode_step if rec[3] else 0.0
            q_cur = (
                (reading - seen_before) / g_eff
                + rec[0] * (reading - rec[1])
                + self.coupling * (reading - rec[4])
                - rec[2]
                - mode_offset
            )
            h_cur = rec[2] + rec[0] * (rec[1] - reading)
            coil_cur = rec[2]
            run_cur = rec[0] > 0.0
            mode_cur = bool(rec[3])

            dist = np.zeros(self.nz, dtype=bool)
            if self.cd_run_prev is not None:
                dist |= (run_cur != self.cd_run_prev)
            if self.cd_mode_prev is not None and mode_cur != self.cd_mode_prev:
                dist[:] = True
                self.cd_has_drift[:] = False
            # Coil ON/OFF edge + 2nd-difference kink (allows smooth winter reheat ramps!)
            if self.cd_coil_prev1 is not None:
                dist |= ((coil_cur > 1.0) != (self.cd_coil_prev1 > 1.0))
                if self.cd_coil_prev2 is not None:
                    d2_c = coil_cur - (2.0 * self.cd_coil_prev1 - self.cd_coil_prev2)
                    dist |= (np.abs(d2_c) > self.COIL_D2_LIMIT)
                else:
                    dist |= (np.abs(coil_cur - self.cd_coil_prev1) > self.COIL_D2_LIMIT)
            # Total HVAC 2nd-difference kink (strict 75 W -> no denver_5 cooling FP!)
            if self.cd_h_prev1 is not None and self.cd_h_prev2 is not None:
                d2_h = h_cur - (2.0 * self.cd_h_prev1 - self.cd_h_prev2)
                dist |= (np.abs(d2_h) > self.HVAC_D2_LIMIT)
            elif self.cd_h_prev1 is not None:
                dist |= (np.abs(h_cur - self.cd_h_prev1) > self.HVAC_D2_LIMIT)

            self.cd_q_cur = q_cur
            self.cd_disturbed = dist
            self.cd_mode_cur = mode_cur

            self.cd_h_prev2 = self.cd_h_prev1
            self.cd_h_prev1 = h_cur.copy()
            self.cd_coil_prev2 = self.cd_coil_prev1
            self.cd_coil_prev1 = coil_cur.copy()
            self.cd_run_prev = run_cur.copy()
            self.cd_mode_prev = mode_cur

    def _ahu_demean_clean(self, raw, clean_mask):
        valid = clean_mask if int(np.sum(clean_mask)) >= 4 else np.ones(self.nz, dtype=bool)
        out = raw - float(np.median(raw[valid]))
        for group in self.members:
            if group.size >= 4:
                g_clean = group[clean_mask[group]]
                ref = g_clean if g_clean.size >= 4 else group
                out[group] = raw[group] - float(np.median(raw[ref]))
        return out

    def _attribute_event(self, ppl, clean_mask, dist_unrel, moved):
        credit = np.zeros(self.nz, dtype=int)
        if int(np.sum(clean_mask)) < 4:
            return credit
        mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
        if mad > 0.25:
            return credit

        # Strategy 1: Exact full match when no disturbed unreleased zone looks plausible
        n_dist_plausible = int(np.sum(dist_unrel & (ppl > 0.50)))
        if n_dist_plausible == 0:
            ambig = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(ppl[z])
                if v >= 0.62 and v > 5.0 * mad:
                    if v <= 1.45:
                        credit[z] = 1
                    elif abs(v - round(v)) <= 0.35:
                        credit[z] = int(round(v))
                    else:
                        ambig = True
                        break
                elif v > max(0.42, 4.5 * mad):
                    ambig = True
                    break
            if ambig or int(credit.sum()) != moved:
                credit[:] = 0
            else:
                return credit

        # Strategy 2: High-SNR partial credit with conservation-of-people guard
        n_dist = int(np.sum(dist_unrel))
        if mad < self.S2_MAX_MAD and n_dist < max(4, int(0.35 * self.nz)):
            n_dist_p = int(np.sum(dist_unrel & (ppl > 0.55)))
            cand = np.zeros(self.nz, dtype=int)
            conflict = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(ppl[z])
                if v >= self.S2_MIN_V and v > self.S2_SIGMA * mad:
                    if v <= 1.30:
                        cand[z] = 1
                    else:
                        conflict = True
                        break
                elif v > max(0.42, 5.5 * mad):
                    conflict = True
                    break
            s_cand = int(cand.sum())
            if (not conflict) and s_cand > 0 and (s_cand + n_dist_p <= moved):
                return cand
        return credit

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        q_cur = self.cd_q_cur
        q_prev = self.cd_q_prev
        if q_cur is not None:
            self.cd_q_prev = q_cur.copy()

        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            self.cd_has_drift[:] = False
            return
        self.peak = max(self.peak, count)
        if older is None:
            return

        change = previous - older
        if change == 0.0:
            if q_cur is not None and q_prev is not None:
                clean_upd = ~self.cd_disturbed
                slope = q_cur - q_prev
                first = clean_upd & (~self.cd_has_drift)
                self.cd_drift = np.where(first, slope, self.cd_drift)
                self.cd_has_drift |= first
                upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
            return

        moved = int(round(abs(change)))
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += moved

        if q_cur is None or q_prev is None or not self.cd_mode_cur:
            return

        pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
        raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
        unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
        clean_mask = (~self.cd_disturbed) & unrel
        dist_unrel = self.cd_disturbed & unrel
        if int(np.sum(clean_mask)) < 4:
            return
        surprise = self._ahu_demean_clean(raw, clean_mask)

        # Unbiased clean-subset calibration (only requires no disturbed zone > 0.45)
        if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
            c_idx = np.flatnonzero(clean_mask)
            c_vals = surprise[c_idx]
            order = np.argsort(c_vals)
            best = float(c_vals[order[-1]])
            second = float(c_vals[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(c_vals)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return

        sig = float(np.median(self.samples))
        people = surprise / sig
        capacity = self._capacity()
        credit = self._attribute_event(people, clean_mask, dist_unrel, moved)
        if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
            self.departures += credit
            self.stats["departures_credited"] += int(credit.sum())
            self.released |= (self.departures >= capacity)

class WinterCleanDriftArrSafeMixin(WinterCleanDriftMixin):
    """Extends WinterCleanDriftMixin with:
    1. _last_credit_tier tracking (1 = Strategy 1 exact match -> deep 8K/7K release;
       2 = Strategy 2 partial credit -> safe 4.5K release inside linear knee).
    2. Ultra-strict morning-arrival + integer-conservation partial_cap / never_arrived unlocker:
       - Learns exact per-zone 06:00 mode-switch step across days.
       - Credits morning arrivals ONLY on exact-match (S1) or ultra-high-SNR S2 (mad<0.08, v>=0.80, v>10*mad).
       - Conservatively increments cd_unattr_poss for any unattributed arrival.
       - After 13:00 (self.leaving), ONLY unlocks partial_cap/never_arrived when morning tracking
         was clean (u_tot <= max(3, int(0.15 * peak_today))), and caps those unlocks at SAFE_RELEASE_K (4.5 K)!
    """
    ENABLE_ARR_SAFE = False

    def reset(self):
        super().reset()
        n = self.nz
        self._last_credit_tier = 1
        self.cd_arrivals = np.zeros(n, dtype=int)
        self.cd_unattr_poss = np.zeros(n, dtype=int)
        self.cd_arr_seen_today = 0
        self.cd_peak_today = 0.0
        self.cd_mode_step_phys = self.mode_step.copy()
        self.cd_mode_step_days = 0
        self.cd_steps_since_mode = 99

    def _observe(self, reading):
        seen_before = self.seen.copy() if self.seen is not None else None
        mode_prev = self.cd_mode_prev
        super()._observe(reading)
        if self.ENABLE_ARR_SAFE and seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            mode_cur = bool(rec[3])
            switched = (mode_prev is not None and mode_cur != mode_prev)
            if switched:
                self.cd_steps_since_mode = 0
            else:
                self.cd_steps_since_mode += 1
            g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
            q_nomode = (
                (reading - seen_before) / g_eff
                + rec[0] * (reading - rec[1])
                + self.coupling * (reading - rec[4])
                - rec[2]
            )
            if switched and mode_cur and self.cd_q_prev is not None:
                est_step = np.clip(q_nomode - self.cd_q_prev, 0.0, 40.0 * self.area)
                if self.cd_mode_step_days == 0:
                    self.cd_mode_step_phys = est_step.copy()
                else:
                    self.cd_mode_step_phys = 0.5 * est_step + 0.5 * self.cd_mode_step_phys
                self.cd_mode_step_days += 1
            self.cd_q_cur = q_nomode - (self.cd_mode_step_phys if mode_cur else 0.0)

    def _attribute_with_tier(self, ppl, clean_mask, dist_unrel, moved, strict=False):
        credit = np.zeros(self.nz, dtype=int)
        if int(np.sum(clean_mask)) < 4:
            return credit, 0
        mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
        if mad > (0.15 if strict else 0.25):
            return credit, 0

        # Strategy 1: Exact full match when no disturbed unreleased zone looks plausible
        n_dist_plausible = int(np.sum(dist_unrel & (ppl > (0.45 if strict else 0.50))))
        if n_dist_plausible == 0:
            ambig = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(ppl[z])
                if v >= 0.62 and v > 5.0 * mad:
                    if v <= 1.45:
                        credit[z] = 1
                    elif abs(v - round(v)) <= 0.35:
                        credit[z] = int(round(v))
                    else:
                        ambig = True
                        break
                elif v > max(0.42, 4.5 * mad):
                    ambig = True
                    break
            if ambig or int(credit.sum()) != moved:
                credit[:] = 0
            else:
                return credit, 1

        # Strategy 2: High-SNR partial credit with conservation-of-people guard
        max_mad = 0.08 if strict else self.S2_MAX_MAD
        min_v = 0.80 if strict else self.S2_MIN_V
        max_v = 1.22 if strict else 1.30
        sig_m = 10.0 if strict else self.S2_SIGMA
        n_dist = int(np.sum(dist_unrel))
        if mad < max_mad and n_dist < max(4, int(0.35 * self.nz)):
            n_dist_p = int(np.sum(dist_unrel & (ppl > 0.50)))
            cand = np.zeros(self.nz, dtype=int)
            conflict = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(ppl[z])
                if v >= min_v and v > sig_m * mad:
                    if v <= max_v:
                        cand[z] = 1
                    else:
                        conflict = True
                        break
                elif v > max(0.40, 5.5 * mad):
                    conflict = True
                    break
            s_cand = int(cand.sum())
            if (not conflict) and s_cand > 0 and (s_cand + n_dist_p <= moved):
                return cand, 2
        return credit, 0

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        q_cur = self.cd_q_cur
        q_prev = self.cd_q_prev
        if q_cur is not None:
            self.cd_q_prev = q_cur.copy()

        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.cd_arrivals[:] = 0
            self.cd_unattr_poss[:] = 0
            self.cd_arr_seen_today = 0
            self.cd_peak_today = 0.0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            self.cd_has_drift[:] = False
            return
        self.peak = max(self.peak, count)
        self.cd_peak_today = max(self.cd_peak_today, count)
        if older is None:
            return

        change = previous - older
        if change == 0.0:
            if q_cur is not None and q_prev is not None:
                clean_upd = ~self.cd_disturbed
                slope = q_cur - q_prev
                first = clean_upd & (~self.cd_has_drift)
                self.cd_drift = np.where(first, slope, self.cd_drift)
                self.cd_has_drift |= first
                upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
            return

        moved = int(round(abs(change)))
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += moved
        else:
            self.cd_arr_seen_today += moved

        if q_cur is None or q_prev is None or not self.cd_mode_cur:
            if change > 0.0 and self.ENABLE_ARR_SAFE:
                self.cd_unattr_poss += moved
            return

        pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
        raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
        unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
        clean_mask = (~self.cd_disturbed) & unrel
        dist_unrel = self.cd_disturbed & unrel
        if int(np.sum(clean_mask)) < 4:
            if change > 0.0 and self.ENABLE_ARR_SAFE:
                self.cd_unattr_poss += moved
            return
        surprise = self._ahu_demean_clean(raw, clean_mask)

        if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
            c_idx = np.flatnonzero(clean_mask)
            c_vals = surprise[c_idx]
            order = np.argsort(c_vals)
            best = float(c_vals[order[-1]])
            second = float(c_vals[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(c_vals)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if self.day_off:
            return

        # Morning arrivals branch
        if change > 0.0:
            if not self.ENABLE_ARR_SAFE:
                return
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                self.cd_unattr_poss += moved
                return
            sig = float(np.median(self.samples))
            people = surprise / sig
            mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
            credit, _ = self._attribute_with_tier(people, clean_mask, dist_unrel, moved, strict=True)
            used = int(credit.sum())
            if used > 0:
                self.cd_arrivals += credit
            rem = moved - used
            if rem > 0:
                if mad < 0.12:
                    plausible = self.cd_disturbed | ((credit == 0) & (people > max(0.25, 4.0 * mad)))
                    if np.any(plausible):
                        self.cd_unattr_poss[plausible] += rem
                    else:
                        self.cd_unattr_poss += rem
                else:
                    self.cd_unattr_poss += rem
            return

        # Afternoon departures branch
        if len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        sig = float(np.median(self.samples))
        people = surprise / sig
        capacity = self._capacity()
        credit, tier = self._attribute_with_tier(people, clean_mask, dist_unrel, moved, strict=False)
        self._last_credit_tier = tier
        if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
            self.departures += credit
            self.stats["departures_credited"] += int(credit.sum())
            self.released |= (self.departures >= capacity)

        # Ultra-safe integer-conservation unlocker for partial_cap & never_arrived (tier 2 -> 4.5 K cap!)
        if (self.ENABLE_ARR_SAFE and self.cd_peak_today > 0 and self.cd_arr_seen_today > 0):
            u_tot = max(0, int(round(self.cd_peak_today)) - int(self.cd_arrivals.sum()))
            # Only unlock on clean mornings where >= 85% of arrivals were strictly attributed
            if u_tot <= max(3, int(0.15 * self.cd_peak_today)):
                explained = int(np.sum(np.maximum(0, self.departures - self.cd_arrivals)))
                u_rem = max(0, u_tot - explained)
                if u_rem < capacity:
                    eff_unattr = np.minimum(self.cd_unattr_poss, u_rem)
                    max_noon = np.minimum(capacity, np.maximum(self.cd_arrivals, self.departures) + eff_unattr)
                    arr_rel = (self.departures >= max_noon) & (~self.released)
                    if np.any(arr_rel):
                        self._last_credit_tier = 2  # keep at safe 4.5 K cap!
                        self.released |= arr_rel

class CleanMaxOccupancyMixin(WinterCleanDriftArrSafeMixin):
    """High-recall, zero-FP conservation-of-people CleanDrift + Morning-Arrival Conservation Unlocker:
    1. Tight physical gain clamp [0.90*gain0, 1.15*gain0] prevents room gain drift from shrinking
       departure peaks into the gray zone (keeps OOD robustness while fixing building_train_2!).
    2. Non-aborting Strategy 2: NEVER throws away crystal-clear 10-sigma departures just because
       another zone is gray or disturbed! Counts all plausible other zones (disturbed + gray) into
       n_other_plausible and credits clear zones whenever s_cand + n_other_plausible <= moved!
       Also supports multi-person same-room departures (v ~ 2.0) and moved==1 unique-peak Tier 2!
    3. Optional ENABLE_ARR_MAX: learns 06:00 mode_step_phys + un-kinks 06:15 pure-cooling step,
       tracks morning arrivals + per-event plausible unattributed mask cd_unattr_poss, enforces
       exact parity check sum(max(A, D)) <= peak_today (auto-disables on any mismatch!), and
       safely unlocks partial_cap & never_arrived rooms after 13:00 inside the 5.0 K linear knee!
    """
    ENABLE_ARR_MAX = False
    ARR_COLD_K = 4.0
    ARR_WARM_K = 4.5
    ARR_UNLOCK_NEVER = True

    def reset(self):
        super().reset()
        self.cd_arr_rel = np.zeros(self.nz, dtype=bool)
        self.cd_arr_day_off = False
        self.cd_mode_step_phys = self.mode_step.copy()
        self.cd_mode_step_days = 0
        self.cd_steps_since_mode = 99

    def _observe(self, reading):
        seen_before = self.seen.copy() if self.seen is not None else None
        mode_prev = self.cd_mode_prev
        h_prev1 = self.cd_h_prev1.copy() if self.cd_h_prev1 is not None else None
        coil_prev = self.cd_coil_prev1.copy() if self.cd_coil_prev1 is not None else None
        # Call grandparent WinterCleanDriftMixin._observe directly via super(), then tighten g_eff & mode_step!
        super(WinterCleanDriftArrSafeMixin, self)._observe(reading)
        if seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
            rec = self.applied[-2]
            mode_cur = bool(rec[3])
            switched = (mode_prev is not None and mode_cur != mode_prev)
            if switched:
                self.cd_steps_since_mode = 0
            else:
                self.cd_steps_since_mode += 1

            # Tight physical gain clamp [0.90, 1.15] * gain0 prevents gain-drift peak shrinkage!
            g_eff = np.clip(self.gain, 0.90 * self.gain0, 1.15 * self.gain0)
            q_nomode = (
                (reading - seen_before) / g_eff
                + rec[0] * (reading - rec[1])
                + self.coupling * (reading - rec[4])
                - rec[2]
            )
            if self.ENABLE_ARR_MAX and switched and mode_cur and self.cd_q_prev is not None:
                est_step = np.clip(q_nomode - self.cd_q_prev, 0.0, 40.0 * self.area)
                if self.cd_mode_step_days == 0:
                    self.cd_mode_step_phys = est_step.copy()
                else:
                    self.cd_mode_step_phys = 0.5 * est_step + 0.5 * self.cd_mode_step_phys
                self.cd_mode_step_days += 1
                if self.cd_mode_step_days >= 2:
                    pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                    if np.all(pure_cool):
                        self.cd_disturbed[:] = False

            ms = self.cd_mode_step_phys if self.ENABLE_ARR_MAX else self.mode_step
            self.cd_q_cur = q_nomode - (ms if mode_cur else 0.0)

            # Step right after 06:00 mode switch: avoid false 2nd-diff kink across 06:00 on pure cooling
            if self.ENABLE_ARR_MAX and self.cd_steps_since_mode == 1 and h_prev1 is not None:
                pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                h_cur = rec[2] + rec[0] * (rec[1] - reading)
                d1_ok = np.abs(h_cur - h_prev1) <= self.HVAC_D2_LIMIT
                self.cd_disturbed = np.where(pure_cool & d1_ok, False, self.cd_disturbed)

    def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
        """Non-aborting conservation-of-people attribution:
        Tier 1: Exact full match when zero disturbed/gray conflict.
        Tier 2: High-SNR partial credit that counts gray & disturbed zones into n_other
                rather than aborting clear peaks! Requires s_cand + n_other <= moved!
        """
        credit = np.zeros(self.nz, dtype=int)
        if int(np.sum(clean_mask)) < 4:
            return credit, 0
        mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
        if mad > (0.16 if strict else 0.25):
            return credit, 0

        # Strategy 1: Exact full match (cleanest -> Tier 1 = 8K/10K release!)
        n_dist_plausible = int(np.sum(dist_unrel & (ppl > (0.45 if strict else 0.50))))
        if n_dist_plausible == 0:
            ambig = False
            for z in range(self.nz):
                if not clean_mask[z] or rem_cap[z] <= 0:
                    continue
                v = float(ppl[z])
                if v >= 0.62 and v > 5.0 * mad:
                    if v <= 1.45:
                        credit[z] = 1
                    elif abs(v - round(v)) <= 0.35 and int(round(v)) <= rem_cap[z]:
                        credit[z] = int(round(v))
                    else:
                        ambig = True
                        break
                elif v > max(0.42, 4.5 * mad):
                    ambig = True
                    break
            if (not ambig) and int(credit.sum()) == moved:
                return credit, 1
            credit[:] = 0

        # Strategy 2 (UPGRADED): Non-aborting high-SNR partial credit with full conservation guard!
        # Count every plausible disturbed OR gray clean zone into n_other; NEVER abort clear peaks!
        max_mad = 0.12 if strict else 0.18
        min_v = 0.75 if strict else 0.70
        sig_m = 8.5 if strict else 7.0
        if mad < max_mad:
            cand = np.zeros(self.nz, dtype=int)
            n_other = int(np.sum(dist_unrel & (ppl > 0.45)))
            for z in range(self.nz):
                if not clean_mask[z] or rem_cap[z] <= 0:
                    continue
                v = float(ppl[z])
                if v >= min_v and v > sig_m * mad:
                    if v <= 1.35:
                        cand[z] = 1
                    elif (not strict) and abs(v - round(v)) <= 0.30 and 2 <= int(round(v)) <= rem_cap[z]:
                        cand[z] = int(round(v))
                    else:
                        # Ambiguous multi-person peak -> reserve its rounded count in n_other
                        n_other += max(1, min(int(rem_cap[z]), int(math.ceil(v - 0.35))))
                elif v > max(0.38, 4.8 * mad):
                    # Gray zone -> reserve 1 slot in n_other instead of aborting clear zones!
                    n_other += 1
            s_cand = int(cand.sum())
            if s_cand > 0 and (s_cand + n_other <= moved):
                return cand, 2

        # Strategy 3 (moved == 1 unique peak): if 1 person left, 0 disturbed plausible,
        # and one clean zone is a unique >=7.5*mad outlier (>=0.52) with 3x separation over #2
        if (not strict) and moved == 1 and n_dist_plausible == 0 and mad < 0.14:
            c_idx = np.flatnonzero(clean_mask & (rem_cap > 0))
            if c_idx.size >= 3:
                c_vals = ppl[c_idx]
                order = np.argsort(c_vals)
                best_i = int(c_idx[order[-1]])
                best_v = float(c_vals[order[-1]])
                sec_v = float(c_vals[order[-2]])
                if best_v >= 0.52 and best_v > 7.5 * mad and best_v > 2.8 * max(sec_v, 0.0) and sec_v < 0.30:
                    credit[best_i] = 1
                    return credit, 2
        return credit, 0

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            self.cd_arr_rel[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        q_cur = self.cd_q_cur
        q_prev = self.cd_q_prev
        if q_cur is not None:
            self.cd_q_prev = q_cur.copy()

        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.cd_arrivals[:] = 0
            self.cd_unattr_poss[:] = 0
            self.cd_arr_seen_today = 0
            self.cd_peak_today = 0.0
            self.released[:] = False
            self.cd_arr_rel[:] = False
            self.cd_arr_day_off = False
            self.leaving = False
            self.day_off = False
            self.cd_has_drift[:] = False
            return
        self.peak = max(self.peak, count)
        self.cd_peak_today = max(self.cd_peak_today, count)
        if older is None:
            return

        change = previous - older
        if change == 0.0:
            if q_cur is not None and q_prev is not None:
                clean_upd = ~self.cd_disturbed
                slope = q_cur - q_prev
                first = clean_upd & (~self.cd_has_drift)
                self.cd_drift = np.where(first, slope, self.cd_drift)
                self.cd_has_drift |= first
                upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
            return

        moved = int(round(abs(change)))
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
            self.cd_arr_rel[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += moved
        else:
            self.cd_arr_seen_today += moved

        if q_cur is None or q_prev is None or not self.cd_mode_cur:
            if change > 0.0 and self.ENABLE_ARR_MAX:
                self.cd_unattr_poss += moved
            return

        pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
        raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
        unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
        clean_mask = (~self.cd_disturbed) & unrel
        dist_unrel = self.cd_disturbed & unrel
        if int(np.sum(clean_mask)) < 4:
            if change > 0.0 and self.ENABLE_ARR_MAX:
                self.cd_unattr_poss += moved
            return
        surprise = self._ahu_demean_clean(raw, clean_mask)

        if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
            c_idx = np.flatnonzero(clean_mask)
            c_vals = surprise[c_idx]
            order = np.argsort(c_vals)
            best = float(c_vals[order[-1]])
            second = float(c_vals[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(c_vals)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if self.day_off:
            return

        capacity = self._capacity()
        # Morning arrivals branch
        if change > 0.0:
            if not self.ENABLE_ARR_MAX:
                return
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                self.cd_unattr_poss += moved
                return
            sig = float(np.median(self.samples))
            people = surprise / sig
            mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
            # On morning arrivals, capacity may still be learning on Day 1 -> allow generous cap >= max(capacity, 2)
            rem_arr = np.maximum(0, max(capacity, 2) - self.cd_arrivals)
            credit, _ = self._attribute_cleanmax(people, clean_mask, dist_unrel, moved, rem_arr, strict=True)
            used = int(credit.sum())
            if used > 0:
                self.cd_arrivals += credit
            rem = moved - used
            if rem > 0:
                if mad < 0.14:
                    plausible = self.cd_disturbed | ((credit == 0) & (people > max(0.28, 4.0 * mad)))
                    if np.any(plausible):
                        self.cd_unattr_poss[plausible] += rem
                    else:
                        self.cd_unattr_poss += rem
                else:
                    self.cd_unattr_poss += rem
            return

        # Afternoon departures branch
        if len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        sig = float(np.median(self.samples))
        people = surprise / sig
        rem_dep = np.maximum(0, capacity - self.departures)
        credit, tier = self._attribute_cleanmax(people, clean_mask, dist_unrel, moved, rem_dep, strict=False)
        self._last_credit_tier = tier
        if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
            self.departures += credit
            self.stats["departures_credited"] += int(credit.sum())
            self.released |= (self.departures >= capacity)

        # Exact parity-checked integer-conservation unlocker for partial_cap & never_arrived!
        if (self.ENABLE_ARR_MAX and (not self.cd_arr_day_off)
                and self.cd_peak_today > 0 and self.cd_arr_seen_today > 0):
            # Self-checking mathematical parity guard: sum(max(A, D)) can NEVER exceed peak_today!
            peak_int = int(round(self.cd_peak_today))
            if int(np.sum(np.maximum(self.cd_arrivals, self.departures))) > peak_int or np.any(self.cd_arrivals > capacity):
                self.cd_arr_day_off = True
                self.cd_arr_rel[:] = False
            else:
                u_tot = max(0, peak_int - int(self.cd_arrivals.sum()))
                if u_tot <= max(4, int(0.25 * peak_int)):
                    explained = int(np.sum(np.maximum(0, self.departures - self.cd_arrivals)))
                    u_rem = max(0, u_tot - explained)
                    if u_rem < capacity:
                        eff_unattr = np.minimum(self.cd_unattr_poss, u_rem)
                        max_noon = np.minimum(capacity, np.maximum(self.cd_arrivals, self.departures) + eff_unattr)
                        # PartCp: confirmed departure(s) >= max_noon
                        arr_part = (self.departures > 0) & (self.departures >= max_noon) & (~self.released)
                        # NeverA: max_noon == 0 (only after building starts emptying, count <= 0.85*peak)
                        if self.ARR_UNLOCK_NEVER and count <= 0.85 * self.cd_peak_today:
                            arr_never = (max_noon == 0) & (~self.released)
                        else:
                            arr_never = np.zeros(self.nz, dtype=bool)
                        self.cd_arr_rel = arr_part | arr_never

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if (self.ENABLE_ARR_MAX and now and engaged and self.OCC_ENABLED
                and not self.sense_dead and not self.day_off and not self.cd_arr_day_off
                and self.leaving and np.any(self.cd_arr_rel)):
            ar = self.cd_arr_rel & (~self.released)
            if np.any(ar):
                low = np.where(ar, np.minimum(low, self.comfort[0] - self.ARR_COLD_K), low)
                high = np.where(ar, np.maximum(high, self.comfort[1] + self.ARR_WARM_K), high)
        return low, high, now, engaged

class CleanMaxWideGainMixin(CleanMaxOccupancyMixin):
    """Non-aborting conservation-of-people Strategy 2 keeping [0.80, 1.80]*gain0 for OOD safety."""
    ENABLE_ARR_MAX = False

    def _observe(self, reading):
        super(WinterCleanDriftArrSafeMixin, self)._observe(reading)

```


## Cách ghép thành CD_Super

```python
class V2CD_SuperV3(FlowResetIdleFixMixin, SafeLearnedDepCleanCoilMixin, DeepTankFullWarmMixin,
                   PerAHULeadHotV3Mixin, CleanMaxWideGainMixin, TripleCombinedV2Safe):
    pass
```
