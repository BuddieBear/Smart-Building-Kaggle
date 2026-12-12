"""Notebook nộp trên nền nmindui: giữ nguyên các cell gốc, chèn cell GroupPolicy, đổi 1 dòng ở cell server."""
import json, sys, copy
NAME = sys.argv[1]
src = json.load(open('/home/user/sb/nm/src/nm.ipynb')); nb = copy.deepcopy(src)
def code(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s}
def md(s): return {'cell_type': 'markdown', 'metadata': {}, 'source': s}
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
head = md("""# INT3405 group — separate start-up memory for mornings after a long setback, on top of *SmartBuildingbynmindui*

**Source.** The controller cells below (setup, `HeatBalanceDispatchPolicy`, server) are nmindui's notebook
*SmartBuildingbynmindui* (Apache-2.0, version 2, public score 0.00953), unchanged.

**Our change** (the cell "Group change", plus one line in the server cell: `HeatBalanceDispatchPolicy` → `GroupPolicy`).
The original controller learns ONE pre-heat scale for every morning (×1.3 after a late morning, ×0.96 after an on-time one),
capped at 3 h. Mornings after a long setback (nobody in the building for more than 24 h: Mondays, the day after a holiday)
are a different physical regime: the whole building fabric has cooled, so they are almost always late, and each late Monday
pushes the shared scale up until every ordinary morning also starts at the 3 h cap. Ordinary mornings now learn only from ordinary mornings; mornings after a long setback use the ordinary scale times
an extra factor that is learned only from such mornings (same x1.3 / x0.96 rule, starting at 1.0), with a 6 h cap.
Local validation on the Round-2 simulator is in our group report.
""")
group = code('''"""Group change: mornings after a long setback get their own learned lead factor and a 6 h cap."""
import numpy as np


class GroupPolicy(HeatBalanceDispatchPolicy):
    LONG_SETBACK_STEPS = 288          # more than 24 h with nobody in the building
    LONG_LEAD_MAX_HOURS = 6.0         # cap on the pre-heat lead after a long setback (ordinary mornings keep 3 h)

    def reset(self):
        super().reset()
        self._last_occ = -10 ** 9
        self._long = True
        self.long_ratio = 1.0         # extra lead factor learned only from mornings after a long setback

    def _targets(self, obs, estimate, hour, day):
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if np.isfinite(count) and count > 0.0:
            self._last_occ = self.k
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if not now:   # the regime of the coming morning is fixed before the comfort period starts
            self._long = self.k - self._last_occ > self.LONG_SETBACK_STEPS
        if not self._long:
            return super()._targets(obs, estimate, hour, day)
        saved_scale, saved_cap = self.lead_scale, self.LEAD_MAX_HOURS
        effective = float(np.clip(saved_scale * self.long_ratio, 0.5, 4.0))
        self.lead_scale, self.LEAD_MAX_HOURS = effective, self.LONG_LEAD_MAX_HOURS
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            if self.lead_scale != effective:   # the original rule just graded this morning (x1.3 late, x0.96 on time)
                self.long_ratio = float(np.clip(self.long_ratio * self.lead_scale / effective, 0.25, 8.0))
            self.lead_scale, self.LEAD_MAX_HOURS = saved_scale, saved_cap
''')
server = nb['cells'][3]; s = ''.join(server['source'])
assert s.count('class SubmissionPolicy(HeatBalanceDispatchPolicy,') == 1
server['source'] = s.replace('class SubmissionPolicy(HeatBalanceDispatchPolicy,', 'class SubmissionPolicy(GroupPolicy,')
nb['cells'] = [head] + nb['cells'][:3] + [group, server] + nb['cells'][4:]
json.dump(nb, open(f'{NAME}.ipynb', 'w'), ensure_ascii=False, indent=1)
print('ok', [c['cell_type'] for c in nb['cells']])
