#!/usr/bin/env python3
"""
Extraction runner (v61 by default): sends each article to each model over
OpenRouter with a system + user prompt (zero-shot) and saves the model's
sourcing table as a 6-column CSV.
It does NOT score anything; scoring is eval_multi_llm_article_v2.py.

Self-contained: needs only `requests` plus the two prompt files and the
article .txt files to annotate.

Which prompts
  --prompt-version V   new_prompts/system_prompt_{V}.txt + new_prompts/user_prompt_{V}_csv.txt
                       (default v61); V is also the output file suffix and
                       names the default --out-root
  --system-prompt PATH / --user-prompt PATH
                       use these files instead (either or both)
  The prompt files are read once at startup and printed, so every call in a
  run uses the same text.

Which articles (pick one)
  --stories N ...   story numbers, looked up as {text-dir}/{N}-*.txt
                    (the {N}-{slug}.txt files storypdf_to_text.py writes)
  --files PATH ...  any article .txt files, e.g. from get_story2.py. A file
                    named {N}-*.txt is labelled story N; any other file is
                    labelled by its file name
  --all             every {N}-*.txt in --text-dir

Prompt handling
  If the user prompt asks for an attached output.csv file, that ending is
  swapped for "print the CSV in a ```csv code block" (see API_SWAPS) -- over
  the API there is nothing to attach. A prompt that never mentions a
  downloadable output.csv is sent as-is.
  Zero-shot because the few-shot bank copies a source's SJ onto later rows,
  which v61 step 9 forbids.
  The 2026-11-10 v61 benchmark run used the v61 user prompt as of commit
  223c676; later v61 patches mean a rerun now will not reproduce it exactly.

Request settings (every model): temperature 0.0, max_tokens 32000,
  reasoning {"exclude": true} (hides reasoning text; does NOT disable reasoning),
  usage {"include": true}. Up to 3 attempts per call.

API key: a line OPENROUTER_API_KEY=sk-or-... in .env next to this file
  (llms-journ-sourcing/.env, already in .gitignore). An exported
  OPENROUTER_API_KEY environment variable overrides it. Never commit a key.

Usage
  some stories, some models, v61 prompts:
    python run_v61.py --stories 54 58 --models sonnet-5-5 gpt-6-1-sol --budget 2
  same stories with the v62 prompts (once new_prompts/*_v62* exist):
    python run_v61.py --prompt-version v62 --stories 54 58 --budget 2
  specific prompt files:
    python run_v61.py --system-prompt my/system.txt --user-prompt my/user.txt --stories 54 --budget 1
  a newly fetched article:
    python run_v61.py --files extracted_articles/Some_new_article.txt --budget 1
  every numbered story in extracted_articles_boilerplate/:
    python run_v61.py --all --budget 60
  check inputs, prompts and payload sizes first (no API calls, no cost): add --dry-run

Outputs (existing CSVs are skipped, so an interrupted run resumes)
  {out-root}/run{R}/story{NN}_{model_tag}_{V}.csv       parsed 6-column table
  {out-root}/run{R}/story{NN}_{model_tag}_{V}_raw.txt   full model response
  {out-root}/usage_log.csv                              one row per call
  default out-root: llm_results/{V}_gt2_benchmark
  (an un-numbered --files article is written as {file name}_{model_tag}_{V}.csv)
"""
import argparse
import csv
import glob
import io
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import NamedTuple

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "new_prompts")
DEFAULT_PROMPT_VERSION = "v61"
PROMPT_VERSION_RE = re.compile(r"^v\d+[a-z]*$")  # v61, v62, v60sj
# A user prompt that asks for an attached output.csv file gets these sentences
# swapped for "print the CSV in a code block" at load time: over the API there
# is nothing to attach (GPT-6.1 refused or returned a data: URI when told to).
# If the prompt mentions the attachment, each sentence must appear exactly
# once, or the run stops: a reworded ending is caught instead of silently
# sending the file-attachment wording.
ATTACHMENT_MARKERS = ("output.csv", "downloadable")
API_SWAPS = [
    ("Now create the full Sourcing Table as a CSV file.",
     "Now create the full Sourcing Table in CSV format."),
    ("Create an actual downloadable CSV file named output.csv containing the full Sourcing Table.\n\n"
     "The final answer must be an actual .csv file, not CSV-formatted text pasted into chat.",
     "Output the full Sourcing Table as CSV text inside a single ```csv code block, with nothing before or after it."),
]
DEFAULT_TEXT_DIR = os.path.join(HERE, "extracted_articles_boilerplate")
ENV_FILE = os.path.join(HERE, ".env")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODELS = {
    "sonnet-5-5": "anthropic/claude-sonnet-5.5",
    "gpt-6-1-sol": "openai/gpt-6.1-sol",
    "gemini-3-1-pro": "google/gemini-3.1-pro-preview",
    "qwen3-7-max": "qwen/qwen3.7-max",
}
TEMPERATURE = 0.0
MAX_TOKENS = 32000
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_S = 900

HEADER = ["Sourced Statement", "Type of Source", "Name of Source",
          "Title of Source", "Source Descriptors", "Source Justification"]
LOG_FIELDS = ["ts", "model", "run", "story", "status", "rows", "prompt_tokens",
              "completion_tokens", "cost_usd", "seconds", "warnings", "error"]
LOG_LOCK = threading.Lock()


class Budget:
    """Running spend shared by every worker. A call starts only while
    spent + one worst-case call (reserve) stays within the cap."""

    def __init__(self, cap: float, reserve: float):
        self.cap, self.reserve, self.spent = cap, reserve, 0.0
        self.lock = threading.Lock()

    def can_start(self) -> bool:
        with self.lock:
            return self.spent + self.reserve <= self.cap

    def add(self, cost: float) -> float:
        with self.lock:
            self.spent += cost or 0.0
            return self.spent


# ---------------------------------------------------------------- inputs

def read(path: str) -> str:
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def load_api_key() -> str:
    """OPENROUTER_API_KEY from .env next to this file; an exported
    OPENROUTER_API_KEY environment variable overrides it."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if os.path.exists(ENV_FILE):
        for line in read(ENV_FILE).splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                if key:
                    return key
    sys.exit(f"no OpenRouter key: add OPENROUTER_API_KEY=... to {ENV_FILE}")


NUMBERED = re.compile(r"^(\d+)-.*\.txt$")


def article_path(text_dir: str, story: int) -> str:
    hits = glob.glob(os.path.join(text_dir, f"{story}-*.txt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"story {story}: expected 1 text file in {text_dir}, found {len(hits)}")
    return hits[0]


class Article(NamedTuple):
    story: str   # story number ("206"), or file name for an un-numbered file; used by --skip and the log
    label: str   # output file prefix: story{NN}, or the file name
    path: str


def article_for(path: str) -> Article:
    name = os.path.basename(path)
    m = NUMBERED.match(name)
    if m:
        n = int(m.group(1))
        return Article(str(n), f"story{n:02d}", path)
    stem = os.path.splitext(name)[0]
    return Article(stem, stem, path)


def resolve_articles(cfg: argparse.Namespace) -> list:
    """Articles chosen by --stories / --files / --all. Raises before any API
    spend if a file is missing or two articles would share an output name."""
    if cfg.stories:
        paths = [article_path(cfg.text_dir, s) for s in cfg.stories]
    elif cfg.files:
        missing = [p for p in cfg.files if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(f"article file(s) not found: {missing}")
        paths = [os.path.abspath(p) for p in cfg.files]
    else:  # --all
        names = [n for n in os.listdir(cfg.text_dir) if NUMBERED.match(n)]
        paths = [os.path.join(cfg.text_dir, n) for n in sorted(names, key=lambda n: int(NUMBERED.match(n).group(1)))]
        if not paths:
            raise FileNotFoundError(f"no {{N}}-*.txt files in {cfg.text_dir}")
    articles = [article_for(p) for p in paths]
    labels = [a.label for a in articles]
    dupes = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dupes:
        raise ValueError(f"several articles share an output label: {dupes}")
    return articles


def api_user_prompt(text: str, name: str = "user prompt") -> str:
    """The user prompt ready for the API: file-attachment wording swapped for a
    code block (if present), %s placeholder removed."""
    text = text.replace("\r\n", "\n")
    if any(marker in text for marker in ATTACHMENT_MARKERS):
        for old, new in API_SWAPS:
            if text.count(old) != 1:
                raise ValueError(f"{name}: asks for an output.csv file but this sentence appears "
                                 f"{text.count(old)} times (expected once) -- update API_SWAPS in "
                                 f"run_v61.py:\n  {old[:90]}...")
            text = text.replace(old, new)
    return text.replace("%s", "")


class Prompts(NamedTuple):
    version: str
    system_path: str
    user_path: str
    system: str   # text sent as the system message
    user: str     # user prompt text, ready for the API (article appended per call)


def load_prompts(version: str, system_path: str = None, user_path: str = None) -> Prompts:
    """Resolve and read the prompt pair once. Raises if a file is missing or
    the user prompt's attachment wording can't be swapped."""
    system_path = system_path or os.path.join(PROMPT_DIR, f"system_prompt_{version}.txt")
    user_path = user_path or os.path.join(PROMPT_DIR, f"user_prompt_{version}_csv.txt")
    for p in (system_path, user_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"prompt file not found: {p}")
    return Prompts(version, system_path, user_path, read(system_path),
                   api_user_prompt(read(user_path), os.path.basename(user_path)))


def build_messages(prompts: Prompts, article_file: str) -> list:
    return [
        {"role": "system", "content": prompts.system},
        {"role": "user", "content": prompts.user + "\n\nArticle:\n" + read(article_file)},
    ]


# ---------------------------------------------------------------- API

def request_body(model: str, messages: list) -> dict:
    return {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning": {"exclude": True},
        "usage": {"include": True},
    }


def call(api_key: str, model: str, messages: list) -> tuple:
    """POST to OpenRouter with retries. Returns (text, usage, seconds)."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            t0 = time.time()
            r = requests.post(OPENROUTER_URL, headers=headers, json=request_body(model, messages),
                              timeout=REQUEST_TIMEOUT_S)
            r.raise_for_status()
            data = r.json()
            if "error" in data and not data.get("choices"):
                raise ValueError(str(data["error"]))
            text = data["choices"][0]["message"]["content"] or ""
            if len(text.strip()) < 10:
                raise ValueError("response too short (finish_reason=%s)" % data["choices"][0].get("finish_reason"))
            return text, data.get("usage") or {}, time.time() - t0
        except Exception as e:  # noqa: BLE001 -- any failure is retried, then reported
            last = e
            print(f"    attempt {attempt} failed: {e}", flush=True)
            if "402" in str(e):  # out of credit: retrying won't help
                break
            time.sleep(5 * attempt)
    raise RuntimeError(f"call failed: {last}")


# ---------------------------------------------------------------- output

def extract_csv_rows(response_text: str) -> tuple:
    """Pull the 6-column table out of a response (fenced or bare).
    Returns (rows or None, warnings). Stops at the first non-6-field row
    once good rows have been read."""
    text = response_text.replace("\r\n", "\n")
    for m in re.finditer(r"```(?:csv)?\s*\n(.*?)\n?```", text, flags=re.DOTALL):
        if "Sourced Statement" in m.group(1):
            text = m.group(1)
            break
    else:
        text = re.sub(r"```(?:csv)?", "", text)
    m = re.search(r'^"?Sourced Statement"?\s*,', text, flags=re.MULTILINE)
    if not m:
        return None, ["no CSV header found"]
    rows, warnings = [], []
    for i, row in enumerate(csv.reader(io.StringIO(text[m.start():].strip()))):
        if i == 0 or not any(f.strip() for f in row):
            continue
        if len(row) != len(HEADER):
            if rows:
                warnings.append(f"stopped at a {len(row)}-field row after {len(rows)} good rows")
                break
            warnings.append(f"skipped {len(row)}-field row")
            continue
        rows.append(row)
    return rows, warnings


def log_usage(out_root: str, row: dict) -> None:
    path = os.path.join(out_root, "usage_log.csv")
    with LOG_LOCK:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


# ---------------------------------------------------------------- run

def run_one(api_key: str, cfg: argparse.Namespace, tag: str, run: int, art: Article, budget: Budget) -> None:
    base = os.path.join(cfg.out_root, f"run{run}", f"{art.label}_{tag}_{cfg.prompts.version}")
    who = f"[{tag} r{run} {art.label}]"
    if os.path.exists(base + ".csv"):
        print(f"  {who} exists, skipped", flush=True)
        return
    if not budget.can_start():
        print(f"  {who} skipped: budget cap ${budget.cap:.2f} reached", flush=True)
        return
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "model": tag, "run": run, "story": art.story}
    try:
        text, usage, secs = call(api_key, MODELS[tag], build_messages(cfg.prompts, art.path))
    except RuntimeError as e:
        print(f"  {who} FAILED: {e}", flush=True)
        log_usage(cfg.out_root, {**rec, "status": "FAILED", "error": str(e)[:200]})
        return
    rows, warnings = extract_csv_rows(text)
    with open(base + "_raw.txt", "w", encoding="utf-8") as f:
        f.write(text)
    if rows:
        with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, quoting=csv.QUOTE_ALL)
            w.writerow(HEADER)
            w.writerows(rows)
    cost = usage.get("cost") or 0.0
    spent = budget.add(cost)
    log_usage(cfg.out_root, {**rec, "status": "ok" if rows else "NO_ROWS", "rows": len(rows or []),
                             "prompt_tokens": usage.get("prompt_tokens"),
                             "completion_tokens": usage.get("completion_tokens"),
                             "cost_usd": cost, "seconds": round(secs, 1),
                             "warnings": "; ".join(warnings)})
    print(f"  {who} {len(rows or [])} rows | ${cost:.4f} | {secs:.0f}s | total ${spent:.2f}"
          + (f" | {'; '.join(warnings)}" if warnings else ""), flush=True)


def run_model(api_key: str, cfg: argparse.Namespace, tag: str, articles: list, budget: Budget) -> None:
    jobs = [(run, a) for run in cfg.runs for a in articles if f"{tag}:{a.story}" not in cfg.skip]
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        for future in [pool.submit(run_one, api_key, cfg, tag, run, a, budget) for run, a in jobs]:
            future.result()


def dry_run(prompts: Prompts, articles: list) -> None:
    for a in articles:
        chars = sum(len(m["content"]) for m in build_messages(prompts, a.path))
        print(f"  {a.label}: {chars:,} chars (~{chars // 4:,} tokens)  <- {a.path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extraction runner: articles x models over OpenRouter, zero-shot")
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--stories", nargs="+", type=int, help="story numbers, read from --text-dir/{N}-*.txt")
    pick.add_argument("--files", nargs="+", help="article .txt files at any path")
    pick.add_argument("--all", action="store_true", help="every {N}-*.txt in --text-dir")
    ap.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION,
                    help="picks new_prompts/system_prompt_{V}.txt and user_prompt_{V}_csv.txt; "
                         "also the output file suffix (default %(default)s)")
    ap.add_argument("--system-prompt", help="system prompt file (overrides --prompt-version's)")
    ap.add_argument("--user-prompt", help="user prompt file (overrides --prompt-version's)")
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    ap.add_argument("--runs", nargs="+", type=int, default=[1])
    ap.add_argument("--text-dir", default=DEFAULT_TEXT_DIR)
    ap.add_argument("--out-root", help="default: llm_results/{prompt-version}_gt2_benchmark")
    ap.add_argument("--skip", nargs="*", default=[], help="model:story pairs not to run, e.g. qwen3-7-max:206")
    ap.add_argument("--workers", type=int, default=3, help="concurrent calls per model")
    ap.add_argument("--budget", type=float, help="hard spend cap in USD for this invocation (required unless --dry-run)")
    ap.add_argument("--reserve", type=float, default=0.50,
                    help="worst-case cost of one call; no call starts unless spent + reserve <= budget")
    ap.add_argument("--dry-run", action="store_true", help="check inputs and print payload sizes; no API calls")
    cfg = ap.parse_args()
    if not cfg.dry_run and cfg.budget is None:
        ap.error("--budget is required unless --dry-run")
    if not PROMPT_VERSION_RE.match(cfg.prompt_version):
        ap.error(f"--prompt-version must look like v61 or v60sj, got {cfg.prompt_version!r}")
    cfg.out_root = cfg.out_root or os.path.join(HERE, "llm_results", f"{cfg.prompt_version}_gt2_benchmark")
    return cfg


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = parse_args()
    try:  # fail fast on bad input before spending anything
        cfg.prompts = load_prompts(cfg.prompt_version, cfg.system_prompt, cfg.user_prompt)
        articles = resolve_articles(cfg)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    print(f"prompts ({cfg.prompts.version}):\n  system: {cfg.prompts.system_path}\n  user:   {cfg.prompts.user_path}",
          flush=True)
    if cfg.dry_run:
        dry_run(cfg.prompts, articles)
        return
    for run in cfg.runs:
        os.makedirs(os.path.join(cfg.out_root, f"run{run}"), exist_ok=True)
    print(f"models={cfg.models} runs={cfg.runs} articles={len(articles)} skip={cfg.skip} "
          f"budget=${cfg.budget:.2f} -> {cfg.out_root}", flush=True)

    api_key = load_api_key()
    budget = Budget(cfg.budget, cfg.reserve)
    threads = [threading.Thread(target=run_model, args=(api_key, cfg, tag, articles, budget))
               for tag in cfg.models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done. spent this invocation: ${budget.spent:.2f}", flush=True)


if __name__ == "__main__":
    main()
