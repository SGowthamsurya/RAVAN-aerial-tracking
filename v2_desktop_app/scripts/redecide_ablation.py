import dataclasses, itertools, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from final_check import check, base
for red, reset, sus in itertools.product([True, False], [False, True], [0.6, 0.0]):
    check(f"redecide {str(red):5s} reset {str(reset):5s} sustained {sus}", dataclasses.replace(base, pursuit_redecide=red, reset_filter_on_stop=reset, sustained_ratio=sus if sus else 0.0, sustained_window_s=0.33 if sus else 0.0001))
