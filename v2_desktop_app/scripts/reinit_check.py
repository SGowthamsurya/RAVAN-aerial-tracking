import dataclasses, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from final_check import check, base
check("keep filter after pursuit, sustained 0.6", base)
check("keep filter after pursuit, edge-only", dataclasses.replace(base, sustained_window_s=0.0001))
check("  + keep filter always", dataclasses.replace(base, keep_filter_when_lost=True))
