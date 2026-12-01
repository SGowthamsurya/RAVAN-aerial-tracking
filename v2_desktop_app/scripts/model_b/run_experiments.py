"""Run a queue of RF-DETR experiments one at a time: train -> evaluate with the harness -> next.  (Strictly sequential: speed numbers need an idle GPU.)

    .venv_train\\Scripts\\python scripts/model_b/run_experiments.py --queue robustness
Each experiment writes models/ravan_custom/model_b/training/<name>/ and docs/model_b/data/exp_<name>.json ; progress lines go to output/model_b/queue_<queue>.log
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PY = sys.executable
T = os.path.join(ROOT, "models", "ravan_custom", "model_b", "training")
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

# name, size, train export, epochs, seed, eval protocol, eval engine kwargs
QUEUES = {
    "robustness": [
        dict(name="rfdetr_s_few_plain_seed1", size="small", export="few_foam__plain", epochs=40, seed=1, proto="few_foam", speed=False),
        dict(name="rfdetr_s_few_plain_seed2", size="small", export="few_foam__plain", epochs=40, seed=2, proto="few_foam", speed=False),
        dict(name="rfdetr_n_few_plain", size="nano", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True),
        dict(name="rfdetr_s_few_blur", size="small", export="few_foam__blur", epochs=40, seed=0, proto="few_foam", speed=True),
        dict(name="rfdetr_s_zero_plain", size="small", export="zero_foam__plain", epochs=40, seed=0, proto="zero_foam", speed=True),
        dict(name="rfdetr_s_holdS1_plain", size="small", export="hold_S1__plain", epochs=40, seed=0, proto="hold_S1", speed=False),
    ],
    "round3": [
        dict(name="rfdetr_s_few_augsb", size="small", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, aug="small_blur"),
        dict(name="rfdetr_s_holdS1_augsb", size="small", export="hold_S1__plain", epochs=40, seed=0, proto="hold_S1", speed=False, aug="small_blur"),
        dict(name="rfdetr_s_zero_augsb", size="small", export="zero_foam__plain", epochs=40, seed=0, proto="zero_foam", speed=False, aug="small_blur"),
    ],
    "round4": [
        dict(name="dfine_n_few_long", arch="dfine", size="n", export="few_foam__plain", epochs=120, seed=0, proto="few_foam", speed=True, lr_scale=4.0),
    ],
    "round6": [
        dict(name="rfdetr_n_few_augsb_r512", size="nano", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, resolution=512, aug="small_blur"),
        dict(name="rfdetr_s_few_augsb_r640", size="small", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, resolution=640, aug="small_blur"),
        dict(name="rfdetr_s_few_augsb_seed1", size="small", export="few_foam__plain", epochs=40, seed=1, proto="few_foam", speed=False, aug="small_blur"),
        dict(name="rfdetr_s_few_augsb_seed2", size="small", export="few_foam__plain", epochs=40, seed=2, proto="few_foam", speed=False, aug="small_blur"),
    ],
    "round7": [
        dict(name="rfdetr_s_holdS2b_overF", size="small", export="hold_S2b__overF", epochs=40, seed=0, proto="hold_S2b", speed=False),
        dict(name="rfdetr_s_holdS2b_long", size="small", export="hold_S2b__plain", epochs=80, seed=0, proto="hold_S2b", speed=False, patience0=True),
    ],
    "round5": [
        dict(name="rfdetr_s_holdS2b", size="small", export="hold_S2b__plain", epochs=40, seed=0, proto="hold_S2b", speed=False, aug="small_blur"),
        dict(name="rfdetr_n_holdS2b_r512", size="nano", export="hold_S2b__plain", epochs=40, seed=0, proto="hold_S2b", speed=False, resolution=512, aug="small_blur"),
    ],
    "round2": [
        dict(name="rfdetr_s_few_plain_r640", size="small", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, resolution=640),
        dict(name="rfdetr_s_few_plain_r768", size="small", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, resolution=768),
        dict(name="rfdetr_n_few_plain_r512", size="nano", export="few_foam__plain", epochs=40, seed=0, proto="few_foam", speed=True, resolution=512),
        dict(name="dfine_n_few_plain", arch="dfine", size="n", export="few_foam__plain", epochs=60, seed=0, proto="few_foam", speed=True),
        dict(name="dfine_s_few_plain", arch="dfine", size="s", export="few_foam__plain", epochs=60, seed=0, proto="few_foam", speed=True),
    ],
}


def log(fh, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--only", default="", help="comma list of experiment names")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "output", "model_b"), exist_ok=True)
    qlog = open(os.path.join(ROOT, "output", "model_b", f"queue_{a.queue}.log"), "a", encoding="utf-8")
    exps = [e for e in QUEUES[a.queue] if not a.only or e["name"] in a.only.split(",")]
    for e in exps:
        out_json = os.path.join(ROOT, "docs", "model_b", "data", f"exp_{e['name']}.json")
        if os.path.isfile(out_json):
            log(qlog, f"skip {e['name']} (result exists)")
            continue
        exp_dir = os.path.join(ROOT, "datasets", "ravan_model_b_v2", "export", e["export"])
        if not os.path.isdir(exp_dir):
            proto, var = e["export"].split("__")
            subprocess.run([PY, os.path.join(HERE, "export_variants.py"), "--protocol", proto, "--variants", var], check=True, env=ENV, cwd=ROOT)
        dfine = e.get("arch") == "dfine"
        repo = os.path.join(ROOT, "models", "ravan_custom", "model_b", "architecture", "D-FINE")
        cfg_path = os.path.join(repo, "configs", "dfine", "custom", f"ravan_{e['name']}.yml")

        def find_ckpt() -> str:
            if dfine:
                for n in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
                    q = os.path.join(T, e["name"], n)
                    if os.path.isfile(q):
                        return q
                return ""
            q = os.path.join(T, e["name"], "checkpoint_best_total.pth")
            return q if os.path.isfile(q) else ""

        ckpt = find_ckpt()
        t0 = time.time()
        if not ckpt:
            log(qlog, f"TRAIN {e['name']} ({e.get('arch', 'rfdetr')} {e['size']}, {e['export']}, seed {e['seed']})")
            if dfine:
                subprocess.run([PY, os.path.join(HERE, "make_dfine_cfg.py"), "--name", e["name"], "--size", e["size"], "--export", e["export"], "--epochs", str(e["epochs"])]
                               + (["--lr-scale", str(e["lr_scale"])] if e.get("lr_scale") else []), check=True, env=ENV, cwd=ROOT)
                pre = os.path.join(ROOT, "models", "ravan_custom", "model_b", "pretrained", {"n": "dfine_n_coco.pth", "s": "dfine_s_obj2coco.pth"}[e["size"]])
                cmd_t, cwd_t = [PY, "-u", "train.py", "-c", cfg_path, "-t", pre, "--use-amp", "--seed", str(e["seed"])], repo
            else:
                cmd_t = [PY, "-u", os.path.join(HERE, "train_rfdetr.py"), "--name", e["name"], "--size", e["size"], "--export", e["export"], "--epochs", str(e["epochs"]),
                         "--seed", str(e["seed"])] + (["--resolution", str(e["resolution"])] if e.get("resolution") else []) + (["--aug", e["aug"]] if e.get("aug") else []) + (["--patience", "0"] if e.get("patience0") else [])
                cwd_t = ROOT
            with open(os.path.join(ROOT, "output", "model_b", f"train_{e['name']}.log"), "w", encoding="utf-8") as lf:
                r = subprocess.run(cmd_t, stdout=lf, stderr=subprocess.STDOUT, env=ENV, cwd=cwd_t)
            ckpt = find_ckpt()
            if r.returncode != 0 or not ckpt:
                log(qlog, f"FAILED training {e['name']} (exit {r.returncode}); see output/model_b/train_{e['name']}.log")
                continue
        log(qlog, f"trained {e['name']} in {time.time() - t0:.0f} s; evaluating on {e['proto']}/test")
        cmd = [PY, "-u", os.path.join(HERE, "ravan_bench.py"), "--root", os.path.join(ROOT, "datasets", "ravan_model_b_v2"), "--protocol", e["proto"], "--part", "test",
               "--engine", (f"dfine:{ckpt}|{cfg_path}" if dfine else f"rfdetr:{ckpt}"), "--clips-per-kind", "3", "--frames", "45", "--out", out_json]
        if not e["speed"]:
            cmd.append("--no-speed")
        with open(os.path.join(ROOT, "output", "model_b", f"bench_{e['name']}.log"), "w", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
        log(qlog, f"evaluated {e['name']} (exit {r.returncode})")
    log(qlog, "QUEUE DONE")
    open(os.path.join(ROOT, "output", "model_b", f"queue_{a.queue}.done"), "w").write("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
