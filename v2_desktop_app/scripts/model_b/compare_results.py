"""Tabulate saved harness results (docs/model_b/data/*.json) into one comparison table.

    python scripts/model_b/compare_results.py docs/model_b/data/yolo_controls_few_foam.json docs/model_b/data/rfdetr_s_few_plain.json ...
    (options: --md  to print a markdown table)
"""
import json
import os
import sys

ROWS = [("mAP50", lambda e: e["still_all"]["mAP50"], "{:.3f}"), ("mAP50-95", lambda e: e["still_all"]["mAP50_95"], "{:.3f}"),
        ("recall@0.5", lambda e: e["still_all"]["recall@op"], "{:.2f}"), ("precision", lambda e: e["still_all"]["precision@op"], "{:.2f}"),
        ("FP/img", lambda e: e["still_all"]["FP_per_image@op"], "{:.2f}"), ("recall@FP<=0.1", lambda e: e["still_all"]["recall@FP/img<=0.1"], "{:.2f}"),
        ("vid missed %", lambda e: 100 * e["video"]["ALL"]["missed_frame_rate"], "{:.0f}"), ("dropouts/100f", lambda e: e["video"]["ALL"]["dropouts_per_100_frames"], "{:.1f}"),
        ("centre err px", lambda e: e["video"]["ALL"]["centre_err_px"], "{:.1f}"), ("centre jitter px", lambda e: e["video"]["ALL"]["centre_jitter_px"], "{:.1f}"),
        ("box jitter", lambda e: e["video"]["ALL"]["box_size_jitter"], "{:.3f}"), ("conf stability", lambda e: e["video"]["ALL"]["conf_abs_diff"], "{:.3f}"),
        ("lat ms mean", lambda e: e["speed"]["total_ms_mean"], "{:.2f}"), ("lat ms p99", lambda e: e["speed"]["total_ms_p99"], "{:.2f}"),
        ("FPS capacity", lambda e: e["speed"]["fps_capacity"], "{:.0f}"), ("infer ms", lambda e: e["speed"]["infer_ms"], "{:.2f}"),
        ("VRAM MiB", lambda e: e["speed"]["vram_used_mb_peak"], "{:.0f}")]


def short(key: str) -> str:
    k = key.replace("\\", "/")
    for tag in ("/weights/best.pt", "/checkpoint_best_total.pth", "/checkpoint_best_ema.pth"):
        k = k.replace(tag, "")
    return os.path.basename(k) if "/" in k else k


def main() -> int:
    md = "--md" in sys.argv
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    cols = []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        for k, e in d["engines"].items():
            cols.append((short(k), d["protocol"], e))
    names = [f"{n}" for n, _, _ in cols]
    w = max(len(r[0]) for r in ROWS) + 1
    sep = " | " if md else "  "
    print(("| " if md else "") + f"{'metric':<{w}}" + "".join(sep + f"{n[:22]:>22}" for n in names) + (" |" if md else ""))
    if md:
        print("|" + "---|" * (len(names) + 1))
    for label, fn, fmt in ROWS:
        cells = []
        for _, _, e in cols:
            try:
                cells.append(fmt.format(fn(e)))
            except Exception:
                cells.append("n/a")
        print(("| " if md else "") + f"{label:<{w}}" + "".join(sep + f"{c:>22}" for c in cells) + (" |" if md else ""))
    ci = [e["still_all"].get("ci95", {}) for _, _, e in cols]
    print(("| " if md else "") + f"{'mAP50 95% CI':<{w}}" + "".join(sep + f"{('%.2f-%.2f' % tuple(c['mAP50'])) if c else 'n/a':>22}" for c in ci) + (" |" if md else ""))
    print(("| " if md else "") + f"{'recall 95% CI':<{w}}" + "".join(sep + f"{('%.2f-%.2f' % tuple(c['recall@op'])) if c else 'n/a':>22}" for c in ci) + (" |" if md else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
