"""The people of the original city are left out here (they are 64 MB of simulated cloth). The parts still say where somebody stands, so this file gives them figures that contain nothing."""
from citykit import ASM
STAND = WALK = SIT = ()
def scatter(*a, **k): pass
stroll = at_rail = on_bench = scatter
def build():
    for i in range(40):
        for s in ("", "_hi", "_md", "_lo", "_b", "_c"): ASM[f"crowd.p{i}{s}"]
