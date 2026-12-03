#!/usr/bin/env python3
"""
Live status of a benchmark run, for checking progress from anywhere.

Reads {out-root}/usage_log.csv (one line per model call, written by run_v62.py)
and writes STATUS.md: per model, stories done per run, calls that were not ok,
spend, and the time of the last call.

    python run_status.py                          # print the status once
    python run_status.py --watch 10 --push        # every 10 min, push STATUS.md to branch run-status

With --push, STATUS.md goes to its own branch (default `run-status`) as a
one-file commit built with git plumbing: the working tree, the index and the
current branch are never touched, so it can run beside the benchmark without
interfering. Check it from any clone:

    git fetch -q origin run-status && git show origin/run-status:STATUS.md
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "llm_results", "v62_benchmark")
VARIANCE = os.path.join(HERE, "benchmarking", "GT data", "variance-subset.csv")


def expected_per_run():
    """Run 1 = all benchmark stories; runs 2 and 3 = the variance subset."""
    texts = os.path.join(HERE, "extracted_articles_boilerplate")
    n_all = sum(1 for f in os.listdir(texts) if f.endswith(".txt") and f.split("-")[0].isdigit())
    n_var = max(0, sum(1 for _ in open(VARIANCE)) - 1) if os.path.exists(VARIANCE) else 0
    return {"1": n_all, "2": n_var, "3": n_var}


def status_md(root):
    path = os.path.join(root, "usage_log.csv")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if not os.path.exists(path):
        return f"# Benchmark run status\n\nUpdated {now}. No usage_log.csv yet in `{root}`.\n"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    exp = expected_per_run()
    done = defaultdict(set)          # (model, run) -> stories with an ok call
    bad = defaultdict(lambda: defaultdict(int))
    spend, last, calls = defaultdict(float), {}, defaultdict(int)
    for r in rows:
        key = (r["model"], str(r["run"]))
        calls[r["model"]] += 1
        spend[r["model"]] += float(r.get("cost_usd") or 0)
        last[r["model"]] = max(last.get(r["model"], ""), r["ts"])
        if r["status"] == "ok":
            done[key].add(r["story"])
        else:
            bad[r["model"]][r["status"]] += 1
    still_bad = defaultdict(int)     # not-ok calls whose story has not succeeded since
    for r in rows:
        if r["status"] != "ok" and r["story"] not in done[(r["model"], str(r["run"]))]:
            still_bad[r["model"]] += 1
    runs = sorted({str(r["run"]) for r in rows})
    lines = [f"# Benchmark run status", "", f"Updated {now} -- {len(rows)} calls logged, "
             f"total spend ${sum(spend.values()):.2f}.", "",
             "| model | " + " | ".join(f"run {k} done" for k in runs) + " | not ok (open) | spend | last call (UTC) |",
             "|---|" + "---|" * len(runs) + "---|---|---|"]
    for m in sorted(calls):
        cells = [f"{len(done[(m, k)])}/{exp.get(k, '?')}" for k in runs]
        nb = ", ".join(f"{s} {n}" for s, n in sorted(bad[m].items())) or "-"
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {nb} ({still_bad[m]}) | ${spend[m]:.2f} | {last[m][:16].replace('T', ' ')} |")
    lines += ["", "\"not ok (open)\": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those "
              "stories have not succeeded on a later try (re-running the same command retries them)."]
    return "\n".join(lines) + "\n"


def git(*args, input=None):
    return subprocess.run(["git", "-C", HERE, *args], input=input, capture_output=True, text=True, check=True).stdout.strip()


def push_status(text, branch, remote):
    """Commit STATUS.md alone to `branch` (parent = its previous tip) and push, without touching the work tree."""
    blob = git("hash-object", "-w", "--stdin", input=text)
    tree = git("mktree", input=f"100644 blob {blob}\tSTATUS.md\n")
    try:
        git("fetch", "-q", remote, branch)
        parent = ["-p", git("rev-parse", "FETCH_HEAD")]
    except subprocess.CalledProcessError:
        parent = []  # first push creates the branch
    commit = git("commit-tree", tree, *parent, "-m", "run status " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    git("push", "-q", remote, f"{commit}:refs/heads/{branch}")


def main():
    ap = argparse.ArgumentParser(description="Status of a run_v62.py benchmark run")
    ap.add_argument("--out-root", default=DEFAULT_ROOT, help="the run's output folder (default: %(default)s)")
    ap.add_argument("--watch", type=float, metavar="MIN", help="repeat every MIN minutes until stopped")
    ap.add_argument("--push", action="store_true", help="push STATUS.md to --branch each time")
    ap.add_argument("--branch", default="run-status")
    ap.add_argument("--remote", default="origin")
    a = ap.parse_args()
    while True:
        text = status_md(a.out_root)
        with open(os.path.join(a.out_root if os.path.isdir(a.out_root) else HERE, "STATUS.md"), "w", encoding="utf-8") as f:
            f.write(text)
        if a.push:
            try:
                push_status(text, a.branch, a.remote)
                print(datetime.now().strftime("%H:%M"), "pushed status to", a.branch, flush=True)
            except subprocess.CalledProcessError as e:  # keep watching; the next round retries
                print("push failed:", (e.stderr or "")[:200], flush=True)
        else:
            print(text, flush=True)
        if not a.watch:
            break
        time.sleep(a.watch * 60)


if __name__ == "__main__":
    sys.exit(main())
