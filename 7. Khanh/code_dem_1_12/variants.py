"""Biến thể của nhóm trên nền ApexCrownPolicy (rishabh). Chỉ ghi đè đúng phần cần thử."""
import rb_policy as rb
from rb_policy import ApexCrownPolicy, SubmissionPolicy as _BaseSub
import numpy as np

class LongLead(ApexCrownPolicy):
    """Sau kỳ vắng dài (cuối tuần/lễ, > 24 h không ai vào): cho phép bắt đầu sưởi sớm hơn.

    Giả thuyết: buổi sáng sau cuối tuần lạnh, tòa nhà (cả khối tường) nguội sâu; mô hình
    hồi phục của từng nhóm AHU được học trên các sáng bình thường nên đoán thiếu thời gian,
    và trần y_max_lead_hours = 3.5 h còn chặn thêm. Kết quả: 06:00 còn thiếu nhiệt, phải bù
    trong giờ có người (bị phạt comfort và sưởi ở nhiệt độ không khí cao nên tốn gas hơn).
    """
    LONG_MAX_LEAD_H = 6.0
    LONG_SAFETY = 1.0
    fired = 0

    def _lead_band(self, obs, low, temperature):
        long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
        if not long_setback:
            return super()._lead_band(obs, low, temperature)
        saved = (self.y_max_lead_hours, self.y_window_hours, self.y_safety)
        self.y_max_lead_hours = max(self.y_max_lead_hours, self.LONG_MAX_LEAD_H)
        self.y_window_hours = max(self.y_window_hours, self.LONG_MAX_LEAD_H)
        self.y_safety = max(self.y_safety, self.LONG_SAFETY)
        try:
            return super()._lead_band(obs, low, temperature)
        finally:
            self.y_max_lead_hours, self.y_window_hours, self.y_safety = saved

class LL6s10(LongLead):
    LONG_MAX_LEAD_H, LONG_SAFETY = 6.0, 1.0
class LL6s15(LongLead):
    LONG_MAX_LEAD_H, LONG_SAFETY = 6.0, 1.5

def make_sub(impl_cls):
    class Sub(_BaseSub):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._impl = impl_cls(building_meta_data, action_spec)
    Sub.__name__ = 'Sub_' + impl_cls.__name__
    return Sub

Sub_LL6s10 = make_sub(LL6s10)
Sub_LL6s15 = make_sub(LL6s15)

class LL6s075(LongLead):
    """Chỉ nới trần (giữ hệ số an toàn 0.75 của tác giả)."""
    LONG_MAX_LEAD_H, LONG_SAFETY = 6.0, 0.75
class LL5s10(LongLead):
    LONG_MAX_LEAD_H, LONG_SAFETY = 5.0, 1.0
Sub_LL6s075 = make_sub(LL6s075)
Sub_LL5s10 = make_sub(LL5s10)

SPH = 12.0
class LLcap(LongLead):
    """Như LL6s10 nhưng chỉ bật khi CHÍNH mô hình của controller báo trần cũ không đủ:
    sau kỳ vắng dài, nếu có nhóm AHU mà thời gian hồi phục dự đoán chạm trần 3.5 h
    (_lead_steps trả về đúng cap), mới nới trần lên 6 h và hệ số an toàn lên 1.0 cho buổi sáng đó.
    Không chạm trần -> chạy đúng code gốc (trùng hệt base)."""
    LONG_MAX_LEAD_H, LONG_SAFETY = 6.0, 1.0

    def reset(self):
        super().reset(); self._ll_on = False; self.ll_triggers = 0

    def _lead_band(self, obs, low, temperature):
        long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        if not long_setback or remaining > self.LONG_MAX_LEAD_H or not self._comfort_day(obs, False):
            self._ll_on = False
            return ApexCrownPolicy._lead_band(self, obs, low, temperature)
        if not self._ll_on:
            out = self._group_outside(obs)
            target = self.comfort_band[0] + float(self.parameters["comfort_margin"]) + self.y_target_margin_K
            cap_old = int(self.y_max_lead_hours * SPH) + 1
            for i, g in enumerate(self.groups):
                if not g.size or not self._ready(i):
                    continue
                if self._y_started is not None and self._y_started[i]:
                    continue
                if self._lead_steps(i, self._gmean(temperature, i), out[i], target, cap_old) >= cap_old:
                    self._ll_on = True; self.ll_triggers += 1
                    break
        if self._ll_on:
            return LongLead._lead_band(self, obs, low, temperature)
        return ApexCrownPolicy._lead_band(self, obs, low, temperature)

Sub_LLcap = make_sub(LLcap)
