"""Biến thể của nhóm trên nền HeatBalanceDispatchPolicy (nmindui)."""
from nm_policy import HeatBalanceDispatchPolicy
import numpy as np

class LongSetbackStart(HeatBalanceDispatchPolicy):
    """Tách 'trí nhớ' giờ sưởi trước của buổi sáng sau kỳ vắng dài (cuối tuần, lễ) khỏi buổi sáng thường.

    Code gốc chỉ có một lead_scale: sáng nào đến muộn thì x1.3, đúng giờ thì x0.96. Sáng thứ Hai sau
    cuối tuần lạnh (cả khối tường nguội) gần như luôn muộn, nên lead_scale bị đẩy lên rồi kéo theo cả
    tuần sưởi sớm thừa; còn chính thứ Hai thì vẫn bị trần 3 h chặn.
    Ở đây: hai lead_scale riêng, và trần riêng cho sáng sau kỳ vắng dài."""
    LONG_SETBACK_STEPS = 288          # > 24 h không có ai
    LONG_LEAD_MAX_HOURS = 6.0
    SPLIT_MEMORY = True

    def reset(self):
        super().reset()
        self._last_occ = -10 ** 9
        self._long = True
        self.lead_scale_long = 1.0

    def _targets(self, obs, estimate, hour, day):
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if np.isfinite(count) and count > 0.0:
            self._last_occ = self.k
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if not now:                                   # chế độ của buổi sáng sắp tới được chốt trước giờ làm
            self._long = self.k - self._last_occ > self.LONG_SETBACK_STEPS
        if not self._long:
            return super()._targets(obs, estimate, hour, day)
        saved_scale, saved_cap = self.lead_scale, self.LEAD_MAX_HOURS
        if self.SPLIT_MEMORY:
            self.lead_scale = self.lead_scale_long
        self.LEAD_MAX_HOURS = self.LONG_LEAD_MAX_HOURS
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            if self.SPLIT_MEMORY:
                self.lead_scale_long, self.lead_scale = self.lead_scale, saved_scale
            self.LEAD_MAX_HOURS = saved_cap

class QuickEmpty(HeatBalanceDispatchPolicy):
    """Nhả ngày trống (lễ) sớm hơn: 30 phút không ai đến thay vì 1 giờ."""
    EMPTY_CONFIRM_HOURS = 0.5

class LongQuick(LongSetbackStart):
    EMPTY_CONFIRM_HOURS = 0.5

class CapOnly(LongSetbackStart):
    """Chỉ nới trần sau kỳ vắng dài, vẫn dùng chung một lead_scale."""
    SPLIT_MEMORY = False

class LongSetbackStart2(LongSetbackStart):
    """Như trên, nhưng 'trí nhớ' của sáng sau kỳ vắng dài khởi đầu ở 2.0 thay vì 1.0."""
    def reset(self):
        super().reset(); self.lead_scale_long = 2.0

class LongRatio(HeatBalanceDispatchPolicy):
    """Sáng sau kỳ vắng dài dùng lead_scale của sáng thường NHÂN với một tỉ số riêng (khởi đầu 1.0),
    tỉ số này chỉ học từ các sáng sau kỳ vắng dài (muộn x1.3, kịp x0.96); trần 6 h cho các sáng này.
    Sáng thường chỉ học từ sáng thường. Ở khí hậu ôn hòa (thứ Hai không muộn) tỉ số giảm dần -> gần như code gốc."""
    LONG_SETBACK_STEPS = 288
    LONG_LEAD_MAX_HOURS = 6.0

    def reset(self):
        super().reset()
        self._last_occ = -10 ** 9
        self._long = True
        self.long_ratio = 1.0

    def _targets(self, obs, estimate, hour, day):
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if np.isfinite(count) and count > 0.0:
            self._last_occ = self.k
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if not now:
            self._long = self.k - self._last_occ > self.LONG_SETBACK_STEPS
        if not self._long:
            return super()._targets(obs, estimate, hour, day)
        saved_scale, saved_cap = self.lead_scale, self.LEAD_MAX_HOURS
        effective = float(np.clip(saved_scale * self.long_ratio, 0.5, 4.0))
        self.lead_scale, self.LEAD_MAX_HOURS = effective, self.LONG_LEAD_MAX_HOURS
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            if self.lead_scale != effective:          # code gốc vừa chấm buổi sáng này: x1.3 hoặc x0.96
                self.long_ratio = float(np.clip(self.long_ratio * self.lead_scale / effective, 0.25, 8.0))
            self.lead_scale, self.LEAD_MAX_HOURS = saved_scale, saved_cap
