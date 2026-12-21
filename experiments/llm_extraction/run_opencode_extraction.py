"""Run the curated extraction with opencode as the extracting agent.

Each call to `opencode run` is a fresh session that gets a handful of input files, the fixed
brief in OPENCODE_TASK.md (which points at EXTRACTION_PROMPT.md), and nothing else, so the model's context never carries
one paper into the next. The JSON it writes is checked here only for being parseable; whether
each value is supported by the paper is decided afterwards, by verify_extractions.py, with the
same rules used for every other extractor.

Usage:
  python experiments/llm_extraction/run_opencode_extraction.py
      [--models M1 M2 ...] [--cooldown 1800] [--batch 3] [--workers 2]
      [--in-dir experiments/llm_extraction/synth_inputs]
      [--out-dir experiments/llm_extraction/synth_outputs] [--limit N] [--only KEY ...]

Pending = input files with no parseable output yet, so the script can be stopped and rerun.
A log line per batch goes to <out-dir>/../opencode_runs.jsonl.
"""

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = "experiments/llm_extraction"

# One line only: on Windows the npm shim for opencode truncates arguments at the first newline,
# so the rules live in OPENCODE_TASK.md and the message just points at it.
MESSAGE = ("Read {brief} and follow it exactly. Input files: {files}. "
           "Output folder: {out_dir}. Reply DONE when all {n} files are written.")


def parse_ok(path):
    try:
        with open(path, encoding="utf-8-sig") as f:  # some models write a byte-order mark
            return isinstance(json.load(f).get("syntheses"), list)
    except (OSError, ValueError, AttributeError):
        return False


def pending(in_dir, out_dir, only, queue=None, min_priority=0):
    keys = sorted(os.path.splitext(n)[0] for n in os.listdir(in_dir) if n.endswith(".txt"))
    if queue and os.path.exists(queue):
        # Priority order from prepare_synth_inputs.py; keys not in the queue go last.
        pr = dict(line.split("\t") for line in open(queue, encoding="utf-8").read().split("\n") if "\t" in line)
        keys = [k for k in keys if int(pr.get(k, 0)) >= min_priority]
        keys.sort(key=lambda k: -int(pr.get(k, 0)))
    if only:
        keys = [k for k in keys if k in set(only)]
    return [k for k in keys if not parse_ok(os.path.join(out_dir, k + ".json"))]


LIMIT_MARKERS = ("usage limit", "rate limit", "429", "too many requests")


def call(exe, model, keys, msg, timeout):
    try:
        p = subprocess.run([exe, "run", "--auto", "--archived", "--model", model,
                            "--title", f"aunp-extract {keys[0]}", msg],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
        return p.returncode, (p.stdout or "")[-300:] + (p.stderr or "")[-300:]
    except subprocess.TimeoutExpired:
        return "timeout", ""


class ModelPool:
    """Free opencode models each have their own usage cap. A model that reports its cap is
    rested for `cooldown` seconds and the batch moves on to the next model in the list."""

    def __init__(self, models, cooldown):
        self.models, self.cooldown = list(models), cooldown
        self.rested_until = {m: 0.0 for m in models}
        self.lock = threading.Lock()

    def pick(self):
        while True:
            with self.lock:
                now = time.time()
                free = [m for m in self.models if self.rested_until[m] <= now]
                if free:
                    return free[0]  # list order is preference order
                wait = min(self.rested_until.values()) - now
            print(f"all models at their usage cap; waiting {wait / 60:.0f} min", flush=True)
            time.sleep(max(wait, 30))

    def rest(self, model):
        with self.lock:
            self.rested_until[model] = time.time() + self.cooldown


def run_batch(exe, pool, keys, in_dir, out_dir, timeout, retries=12):
    """One fresh opencode session per attempt. Each attempt records which model wrote which
    files, so per-model verification rates can be reported."""
    t0, attempts, rc, tail = time.time(), [], None, ""
    while len(attempts) < retries:
        todo = [k for k in keys if not parse_ok(os.path.join(out_dir, k + ".json"))]
        if not todo:
            break
        model = pool.pick()
        files = ", ".join(f"{in_dir}/{k}.txt" for k in todo)
        msg = MESSAGE.format(brief=f"{HERE}/OPENCODE_TASK.md", files=files, out_dir=out_dir,
                             n=len(todo))
        rc, tail = call(exe, model, todo, msg, timeout)
        wrote = [k for k in todo if parse_ok(os.path.join(out_dir, k + ".json"))]
        limited = any(m in tail.lower() for m in LIMIT_MARKERS)
        attempts.append({"model": model, "wrote": wrote, "rc": rc, "limited": limited})
        if limited:
            pool.rest(model)
            continue
        if rc == 0:
            break  # finished normally; anything still missing is reported, not looped on
        time.sleep(10)
    ok = [k for k in keys if parse_ok(os.path.join(out_dir, k + ".json"))]
    return {"keys": keys, "ok": ok, "attempts": attempts, "rc": rc,
            "seconds": round(time.time() - t0), "tail": tail.strip()[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "opencode/deepseek-v4.1-flash-free", "opencode/big-pickle",
        "opencode/mimo-v2.6-flash-free", "opencode/nemotron-3.5-super-vl-free",
        "opencode/hy4-flash-free"], help="preference order; rotated when one hits its cap")
    ap.add_argument("--cooldown", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--in-dir", default=f"{HERE}/synth_inputs")
    ap.add_argument("--out-dir", default=f"{HERE}/synth_outputs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--queue", default=f"{HERE}/synth_queue.txt",
                    help="priority order written by prepare_synth_inputs.py")
    ap.add_argument("--min-priority", type=int, default=0)
    a = ap.parse_args()

    exe = shutil.which("opencode")
    if not exe:
        raise SystemExit("opencode not found on PATH")
    os.makedirs(a.out_dir, exist_ok=True)
    todo = pending(a.in_dir, a.out_dir, a.only, a.queue, a.min_priority)
    if a.limit:
        todo = todo[:a.limit]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    log = os.path.join(os.path.dirname(a.out_dir.rstrip("/")), "opencode_runs.jsonl")
    print(f"{len(todo)} papers pending -> {len(batches)} batches of {a.batch}, "
          f"{a.workers} at a time, models {', '.join(a.models)}", flush=True)
    pool = ModelPool(a.models, a.cooldown)
    done = failed = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_batch, exe, pool, b, a.in_dir, a.out_dir, a.timeout)
                for b in batches]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            done += len(r["ok"])
            failed += len(r["keys"]) - len(r["ok"])
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            used = ",".join(x["model"].split("/")[-1] for x in r["attempts"] if x["wrote"])
            print(f"[{i}/{len(batches)}] {len(r['ok'])}/{len(r['keys'])} written by {used or '-'} "
                  f"({r['seconds']}s) | total written {done}, missing {failed}", flush=True)
    print("finished; rerun to retry the missing ones", flush=True)


if __name__ == "__main__":
    main()
