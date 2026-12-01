"""Visual labelling by sheets: frames from the label_tool queue are rendered 9 per sheet with an 80-px coordinate grid (full-resolution pixels), the model's
suggestion (yellow, with confidence) and brightened dim frames; the labeller answers per tile and the answers are written to the same manual.json as
label_tool.py (who labelled each frame is recorded in manual_labeller.json).

    python scripts/model_b/label_sheets.py make  --session session_01 --sheets 5            # next 5 sheets of unanswered frames
    python scripts/model_b/label_sheets.py apply --session session_01 --sheet 0003 --answers "{\"1\":\"ok\",\"2\":[400,120,520,560],\"3\":\"none\"}"
Answers per tile: "ok" (accept the yellow suggestion) | [x1, y1, x2, y2] in FULL-resolution pixels | "none" (no rocket visible) | "skip" (unsure)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from label_tool import VID, Video, build_queue          # noqa: E402

TW, TH, HDR = 512, 288, 18                               # tile = 0.4 x 1280x720
SC = TW / 1280.0


def paths(session):
    lab = os.path.join(VID, "labels", session)
    return lab, os.path.join(lab, "manual.json"), os.path.join(lab, "manual_labeller.json"), os.path.join(VID, "review", session, "label_sheets")


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def tile(f, gain, sug, title):
    im = cv2.resize(f, (TW, TH), interpolation=cv2.INTER_AREA)
    if gain > 1.05:
        im = cv2.convertScaleAbs(im, alpha=gain)
    over = im.copy()
    for i in range(1, 16):
        x = int(round(i * 80 * SC))
        cv2.line(over, (x, 0), (x, TH), (255, 255, 255), 1)
    for j in range(1, 9):
        y = int(round(j * 80 * SC))
        cv2.line(over, (0, y), (TW, y), (255, 255, 255), 1)
    im = cv2.addWeighted(over, 0.28, im, 0.72, 0)
    for i in range(16):
        cv2.putText(im, str(i), (int(i * 80 * SC) + 2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)
    for j in range(1, 9):
        cv2.putText(im, str(j), (2, int(j * 80 * SC) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA)
    if sug is not None:
        cv2.rectangle(im, (int(sug[0] * SC), int(sug[1] * SC)), (int(sug[2] * SC), int(sug[3] * SC)), (0, 220, 255), 1)
        cv2.putText(im, f"{sug[4]:.2f}", (int(sug[0] * SC), max(10, int(sug[1] * SC) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA)
    out = np.zeros((TH + HDR, TW, 3), np.uint8)
    out[HDR:] = im
    cv2.putText(out, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make(a):
    lab, man_p, who_p, sheet_dir = paths(a.session)
    os.makedirs(sheet_dir, exist_ok=True)
    raw = os.path.join(VID, "raw", a.session)
    man = json.load(open(os.path.join(raw, "session.json"), encoding="utf-8"))
    segs = [s for s in man["segments"] if not s["scenario"].startswith(("empty", "friendly"))]
    done = load(man_p)
    pending = set()
    for f in os.listdir(sheet_dir):
        if f.endswith(".json"):
            for it in json.load(open(os.path.join(sheet_dir, f), encoding="utf-8"))["items"]:
                pending.add((it["take"], it["frame"]))
    if a.pairs:                                        # the frame after every labelled box in slow / fast takes: displacement over 1/30 s = speed
        q = []
        for sg in segs:
            if sg["scenario"].split("_")[0] not in ("slow", "fast"):
                continue
            if a.takes and sg["file"] not in a.takes.split(","):
                continue
            from video_frames import run_ids, runs
            ids, rr = run_ids(a.session, sg["file"]), runs(a.session, sg["file"])
            labelled_runs = {ids[int(t)] for t in done.get(sg["file"], {}) if int(t) < len(ids)}
            for t, v in sorted(done.get(sg["file"], {}).items(), key=lambda kv: int(kv[0])):
                if not isinstance(v, list) or int(t) >= len(ids):
                    continue
                r = ids[int(t)]
                for nr in ((r - 1, r + 1) if a.both_sides else (r + 1,)):         # neighbouring DISTINCT images (the camera repeats each image)
                    if 0 <= nr < len(rr) and nr not in labelled_runs:
                        n = rr[nr][0]
                        if (sg["file"], n) not in pending and (sg["file"], n, 9) not in q:
                            q.append((sg["file"], n, 9))
                            labelled_runs.add(nr)
    else:
        q = [x for x in build_queue(segs, done) if (x[0], x[1]) not in pending]
    if a.max_round:
        q = [x for x in q if x[2] <= a.max_round]
    if a.only_kind:
        q = [x for x in q if x[0].split("_")[1] in a.only_kind.split(",")]
    sugg = {}
    for s in segs:
        p = os.path.join(lab, s["file"].replace(".avi", ".json"))
        rd = load(p).get("raw_detections", {})
        sugg[s["file"]] = {int(t): d[0] for t, d in rd.items() if d and d[0][4] >= a.suggest}
    if a.suggest_from:                                    # suggestions from a newer model (written by suggest mode of label_video)
        extra = load(a.suggest_from)
        for take, d in extra.items():
            sugg[take] = {int(t): r for t, r in d.items() if r and r[4] >= a.suggest}
    existing = [int(f.split("_")[1][:4]) for f in os.listdir(sheet_dir) if f.startswith(("sheet_", "done_")) and f.endswith(".json")]
    nxt = max(existing, default=-1) + 1
    vids, gains = {}, {}
    seg_by = {s["file"]: s for s in segs}
    made = []
    for k in range(a.sheets):
        items = q[k * 9:(k + 1) * 9]
        if not items:
            break
        tiles, meta = [], []
        for n, (take, t, lvl) in enumerate(items, 1):
            if take not in vids:
                vids[take] = Video(os.path.join(raw, take))
            f = vids[take].get(t)
            if take not in gains:
                g = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).mean()
                gains[take] = float(np.clip(120.0 / max(g, 1.0), 1.0, 5.0))
            sg = sugg.get(take, {}).get(t)
            short = take.split("_take")[0][3:] + "_t" + take.split("_take")[1][0]
            tiles.append(tile(f, gains[take], sg, f"#{n}  {short}  f{t}" + (f"  x{gains[take]:.1f}" if gains[take] > 1.05 else "")))
            meta.append(dict(n=n, take=take, frame=t, round=lvl, suggestion=[round(float(v), 1) for v in sg] if sg is not None else None))
        while len(tiles) < 9:
            tiles.append(np.zeros((TH + HDR, TW, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[r * 3:(r + 1) * 3]) for r in range(3)])
        sid = f"{nxt + k:04d}"
        cv2.imwrite(os.path.join(sheet_dir, f"sheet_{sid}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump(dict(sheet=sid, items=meta), open(os.path.join(sheet_dir, f"sheet_{sid}.json"), "w"), indent=0)
        made.append(sid)
    left = len(q) - sum(1 for _ in made) * 9
    print(f"made sheets {made}; about {max(0, left)} frames still queued" + (f" (rounds <= {a.max_round})" if a.max_round else ""))
    return 0


def apply(a):
    lab, man_p, who_p, sheet_dir = paths(a.session)
    meta = json.load(open(os.path.join(sheet_dir, f"sheet_{a.sheet}.json"), encoding="utf-8"))
    ans = json.loads(a.answers)
    done, who = load(man_p), load(who_p)
    n_ok = 0
    for it in meta["items"]:
        v = ans.get(str(it["n"]))
        if v is None:
            raise SystemExit(f"sheet {a.sheet}: no answer for tile #{it['n']}")
        if v == "ok":
            if it["suggestion"] is None:
                raise SystemExit(f"sheet {a.sheet} tile #{it['n']}: 'ok' but there is no suggestion")
            v = it["suggestion"][:4] + [0]
        elif isinstance(v, list):
            x1, y1, x2, y2 = [float(x) for x in v[:4]]
            if not (0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720):
                raise SystemExit(f"sheet {a.sheet} tile #{it['n']}: box out of range {v}")
            v = [x1, y1, x2, y2, 0]
        elif v not in ("none", "skip"):
            raise SystemExit(f"sheet {a.sheet} tile #{it['n']}: bad answer {v!r}")
        done.setdefault(it["take"], {})[str(it["frame"])] = v
        who.setdefault(it["take"], {})[str(it["frame"])] = a.labeller
        n_ok += 1
    json.dump(done, open(man_p, "w", encoding="utf-8"), indent=0)
    json.dump(who, open(who_p, "w", encoding="utf-8"), indent=0)
    os.replace(os.path.join(sheet_dir, f"sheet_{a.sheet}.json"), os.path.join(sheet_dir, f"done_{a.sheet}.json"))
    print(f"sheet {a.sheet}: {n_ok} answers saved; total answered {sum(len(v) for v in done.values())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--session", required=True)
    m.add_argument("--sheets", type=int, default=5)
    m.add_argument("--max-round", type=int, default=0)
    m.add_argument("--suggest", type=float, default=0.3)
    m.add_argument("--suggest-from", default="")
    m.add_argument("--only-kind", default="", help="comma list of scenario kinds to queue, e.g. fast")
    m.add_argument("--takes", default="", help="comma list of take files (with --pairs)")
    m.add_argument("--both-sides", action="store_true", help="with --pairs: queue the frame before AND after every labelled box")
    m.add_argument("--pairs", action="store_true", help="queue the frame after every labelled box in slow / fast takes (for speed measurement)")
    p = sub.add_parser("apply")
    p.add_argument("--session", required=True)
    p.add_argument("--sheet", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--labeller", default="claude-visual")
    a = ap.parse_args()
    return make(a) if a.cmd == "make" else apply(a)


if __name__ == "__main__":
    sys.exit(main())
