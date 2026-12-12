"""Nạp nguyên văn HeatBalanceDispatchPolicy (cell 2 notebook nmindui)."""
from pathlib import Path
exec(compile(Path('/home/user/sb/nm/nm_src.py').read_text(), 'nm_src', 'exec'), globals())
class SubmissionPolicy(HeatBalanceDispatchPolicy):
    pass
