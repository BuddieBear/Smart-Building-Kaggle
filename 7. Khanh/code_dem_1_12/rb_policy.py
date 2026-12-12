"""Nạp nguyên văn ApexCrownPolicy (cell 3 của notebook rishabh) + wrapper SubmissionPolicy (cell 4, bỏ dòng chạy server)."""
import sys, re
from pathlib import Path
RB = Path('/home/user/sb/rb')
sys.path.insert(0, str(RB / 'mods')); sys.path.insert(0, '/home/user/sb/rbwork')
exec(compile((RB / 'cell3.py').read_text(), 'cell3', 'exec'), globals())
_c4 = (RB / 'cell4.py').read_text()
_c4 = _c4[:_c4.index('smart_buildings_inference_server.SmartBuildingsInferenceServer')]
exec(compile(_c4, 'cell4', 'exec'), globals())
