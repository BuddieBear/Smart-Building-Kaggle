"""Tạo notebook nộp: giữ nguyên các cell của rishabh, chèn 1 cell lớp của nhóm, đổi 1 dòng ở cell server."""
import json, sys, copy
NAME = sys.argv[1]
src = json.load(open('/home/user/sb/rb/src/rb.ipynb'))
nb = copy.deepcopy(src)
def code(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s}
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s}
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
head = md("""# INT3405 group — earlier start after long setbacks, on top of *Smart Buildings Competition | Beginner Friendly*

**Source.** Every controller cell below (cells 1–3 and the server cell) is Rishabh Bafna's notebook
*Smart Buildings Competition | Beginner Friendly* (Apache-2.0, version 15, public score 0.00963), unchanged.
It is built on Apache-2.0 components by Daniel Wu, MorS1337/sbx, jazivxt and penguin069.

**Our change** (the cell "Group change", plus one line in the server cell: `ApexCrownPolicy(` → `GroupPolicy(`).
Only on a morning after a **long setback** (nobody in the building for more than 24 h: a weekend or a holiday),
and only when the controller's own per-AHU-group recovery model says the original 3.5 h cap on the pre-heat lead
is not enough (its predicted lead hits that cap), the lead cap is raised to 6 h and the safety factor from 0.75 to
1.0 for that morning. Every other morning runs the original code path unchanged.

**Why.** After a cold weekend the whole building fabric has cooled; the recovery model is learned on ordinary
mornings and the 3.5 h cap × 0.75 limits the start to about 2.7 h before 06:00. The building then reaches
06:00 several kelvin short, and the rest has to be made up during occupied hours: a large comfort penalty
(most of a cold month's comfort penalty falls on these mornings) and dearer heat (warm room air, 30 % cold
outdoor air). Local validation on the Round-2 simulator is in our group report.
""")
group = code('''"""Group change: earlier optimum start after a long setback, only when the original lead cap binds."""

_GROUP_SPH = 12.0  # steps per hour


class GroupPolicy(ApexCrownPolicy):
    LONG_MAX_LEAD_H = 6.0   # lead cap after a long setback (original: y_max_lead_hours = 3.5)
    LONG_SAFETY = 1.0       # safety factor after a long setback (original: y_safety = 0.75)

    def reset(self):
        super().reset()
        self._ll_on = False

    def _long_setback_band(self, obs, low, temperature):
        saved = (self.y_max_lead_hours, self.y_window_hours, self.y_safety)
        self.y_max_lead_hours = max(self.y_max_lead_hours, self.LONG_MAX_LEAD_H)
        self.y_window_hours = max(self.y_window_hours, self.LONG_MAX_LEAD_H)
        self.y_safety = max(self.y_safety, self.LONG_SAFETY)
        try:
            return super()._lead_band(obs, low, temperature)
        finally:
            self.y_max_lead_hours, self.y_window_hours, self.y_safety = saved

    def _lead_band(self, obs, low, temperature):
        long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        if not long_setback or remaining > self.LONG_MAX_LEAD_H or not self._comfort_day(obs, False):
            self._ll_on = False
            return super()._lead_band(obs, low, temperature)
        if not self._ll_on:
            out = self._group_outside(obs)
            target = self.comfort_band[0] + float(self.parameters["comfort_margin"]) + self.y_target_margin_K
            cap_old = int(self.y_max_lead_hours * _GROUP_SPH) + 1
            for i, group in enumerate(self.groups):
                if not group.size or not self._ready(i):
                    continue
                if self._y_started is not None and self._y_started[i]:
                    continue
                if self._lead_steps(i, self._gmean(temperature, i), out[i], target, cap_old) >= cap_old:
                    self._ll_on = True  # latched until this morning's window closes
                    break
        if self._ll_on:
            return self._long_setback_band(obs, low, temperature)
        return super()._lead_band(obs, low, temperature)
''')
server = nb['cells'][4]
s = ''.join(server['source']); assert s.count('ApexCrownPolicy(building_meta_data, action_spec)') == 1
server['source'] = s.replace('ApexCrownPolicy(building_meta_data, action_spec)', 'GroupPolicy(building_meta_data, action_spec)')
nb['cells'] = [head] + nb['cells'][:4] + [group, server] + nb['cells'][5:]
json.dump(nb, open(f'{NAME}.ipynb', 'w'), ensure_ascii=False, indent=1)
print('ok', NAME, [c['cell_type'] for c in nb['cells']])
