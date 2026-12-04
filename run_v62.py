#!/usr/bin/env python3
"""
Extraction runner (v62 by default; renamed from run_v62.py 2026-12-02): sends each article to each model over
OpenRouter with a system + user prompt -- zero-shot, or few-shot with an
examples bank -- and saves the model's sourcing table as a 6-column CSV.
It does NOT score anything; scoring is eval_multi_llm_article_v2.py.

Self-contained: needs only `requests` plus the two prompt files, the article
.txt files to annotate, and (for few-shot) an examples bank .json.

Which prompts
  --prompt-version V   new_prompts/system_prompt_{V}.txt + new_prompts/user_prompt_{V}_csv.txt
                       (default v62); V is also the output file suffix and
                       names the default --out-root
  --system-prompt PATH / --user-prompt PATH
                       use these files instead (either or both)
  The prompt files are read once at startup and printed, so every call in a
  run uses the same text.

Few-shot (optional; default is zero-shot)
  --few-shot BANK.json   an examples bank in the few_shot_examples/ format
                         (csv_field_order + examples[].article_excerpt /
                         correct_annotation / source.full_story_example). A bare
                         file name is also looked up in few_shot_examples/.
  The examples go between the system prompt and the real request, as
  user (excerpt) / assistant (correct annotation as CSV) turns, with whatever
  prompts the run uses:
    [system prompt] [ex1 user] [ex1 answer] ... [exN user] [exN answer]
    [user prompt + "Article:" + target article]
  Single-passage examples first, full-story examples last (closest to the real
  task); full-story excerpts are prefixed "Article:\\n" like the real request;
  a cache_control marker on the last example answer caches the shared prefix.
  --few-shot-empty null|blank   how an empty field is written in the example
                         answers (default null, matching what the prompts ask
                         for; blank reproduces the original v1 builder).
  This matches few_shot_examples/build_payload_v2.py as used for the v60
  benchmark (null_empty=True, Sourced Statement kept, "Article:" prefix).
  CAUTION: examples_bank.json / examples_bank_v2.json were annotated under
  v60 rules; their answers repeat a source's SJ on later rows, which v61
  step 9 forbids. Use a bank revised to the prompt version you run.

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
  The 2026-11-10 v61 benchmark run was zero-shot with the v61 user prompt as
  of commit 223c676; later v61 patches mean a rerun now will not reproduce it
  exactly.

Request settings (every model): temperature 0.0, max_tokens 32000,
  reasoning {"exclude": true} (hides reasoning text; does NOT disable reasoning),
  usage {"include": true}, seed 62, reasoning effort medium. Up to 5 attempts per call.

API key: a line OPENROUTER_API_KEY=sk-or-... in .env next to this file
  (llms-journ-sourcing/.env, already in .gitignore). An exported
  OPENROUTER_API_KEY environment variable overrides it. Never commit a key.

Usage
  some stories, some models, v62 prompts, zero-shot:
    python run_v62.py --stories 54 58 --models sonnet-5-5 gpt-6-1-sol --budget 2
  same, few-shot with an examples bank:
    python run_v62.py --stories 54 58 --few-shot examples_bank_v2.json --budget 3
  an earlier prompt version:
    python run_v62.py --prompt-version v61 --stories 54 58 --budget 2
  specific prompt files:
    python run_v62.py --system-prompt my/system.txt --user-prompt my/user.txt --stories 54 --budget 1
  a newly fetched article:
    python run_v62.py --files extracted_articles/Some_new_article.txt --budget 1
  every numbered story in extracted_articles_boilerplate/:
    python run_v62.py --all --budget 60
  check inputs, prompts, examples and payload sizes first (no API calls, no
  cost): add --dry-run

What the model sees (R1, 2026-12-02): the article's title + body only, via
  article_body() (same as v10-extract-multiple-LLMs.py). The metadata header
  (Title/Author/Date/URL, or the older Headline/Subtitle/Date/Publisher
  block) is dropped, and the title is put back on top if the body doesn't
  already open with it. GT annotates the body only (dev-doc item 69).

Checks on every response (R3-R7, 2026-12-02)
  finish_reason is logged. "length" (the output hit --max-tokens) marks the
  call TRUNCATED: the rows parsed so far are saved as ..._TRUNCATED.csv, not
  .csv, so a resumed run retries that story (raise --max-tokens for it).
  A malformed row (not 6 fields) no longer stops the parser: every good row
  is kept and each bad one goes, with its raw text, to ..._row_issues.csv.
  A Type of Source outside the six types + Unresolved is kept as written and
  also listed in ..._row_issues.csv. The log records the model and provider
  OpenRouter actually served, a short hash of each prompt file, max_tokens
  and the body length.

Story order and size (2026-12-02)
  --order number|shortest|longest (default number) and --min-chars /
  --max-chars (body length after article_body) let a run do the short
  stories first and the long ones later, e.g.
    --all --max-chars 15000
    --all --min-chars 15001 --max-tokens 64000

Outputs (existing CSVs are skipped, so an interrupted run resumes)
  {out-root}/run{R}/story{NN}_{model_tag}_{V}.csv       parsed 6-column table
  {out-root}/run{R}/story{NN}_{model_tag}_{V}_raw.txt   full model response
  {out-root}/run{R}/story{NN}_{model_tag}_{V}_TRUNCATED.csv   rows from a cut-off response
  {out-root}/run{R}/story{NN}_{model_tag}_{V}_row_issues.csv  malformed / off-list-type rows
  {out-root}/usage_log.csv                              one row per call
  default out-root: llm_results/{V}_benchmark (zero-shot) or
                    llm_results/{V}_fewshot_{bank name} (few-shot), so the two
                    never mix or skip each other's files
  (an un-numbered --files article is written as {file name}_{model_tag}_{V}.csv)
"""
import argparse
import csv
import glob
import hashlib
import io
import json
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
FEW_SHOT_DIR = os.path.join(HERE, "few_shot_examples")
DEFAULT_PROMPT_VERSION = "v62"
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

# Benchmark models (dev-doc item 80, A6, user 2026-12-02): two tiers, one model per
# provider in each. --tier picks a tier; --models picks tags.
MODEL_TIERS = {
    "small": {
        "haiku-5-5": "anthropic/claude-haiku-5.5",
        "gpt-6-luna": "openai/gpt-6-luna",
        "gemini-3-8-flash": "google/gemini-3.8-flash",
        "qwen3-8-flash": "qwen/qwen3.8-flash",
        "deepseek-v4-1-flash": "deepseek/deepseek-v4.1-flash",
    },
    "flagship": {
        "sonnet-5-5": "anthropic/claude-sonnet-5.5",
        "gpt-6-1-sol": "openai/gpt-6.1-sol",
        "gemini-4-hydrogen": "google/gemini-4-hydrogen",
        "qwen4-max": "qwen/qwen4-max",
        "deepseek-v4-pro": "deepseek/deepseek-v4-pro",
    },
    # possible run 3 (2026-12-03): tested, not yet decided
    "candidates": {
        "nemotron-3-ultra": "nvidia/nemotron-3-ultra-550b-a55b",
        "gpt-oss-120b": "openai/gpt-oss-120b",
        "llama-4-maverick": "meta-llama/llama-4-maverick",
        "mistral-large-4": "mistralai/mistral-large-4-0",
    },
}
MODELS = {tag: mid for tier in MODEL_TIERS.values() for tag, mid in tier.items()}
# Prompt caching (2026-12-02): the system prompt and the fixed user prompt (~25k of ~32k
# input tokens) are the same on every call. OpenAI, Gemini and DeepSeek cache a repeated
# prefix automatically; Anthropic caches only at explicit cache_control breakpoints, and
# Qwen4 Max lists an explicit cache-write price -- so those get breakpoints. Cached tokens
# are logged per call (usage_log.csv: cached_tokens).
EXPLICIT_CACHE_PREFIXES = ("anthropic/", "qwen/qwen4-max", "google/")
# Open-weights models are served by many hosts at different precisions (some fp4); a host
# switch also breaks the cache. Pin each to one host, no fallback (2026-12-02 cache check).
# The served provider is logged on every call.
PROVIDER_PIN = {
    "deepseek/deepseek-v4.1-flash": {"order": ["DeepInfra"], "allow_fallbacks": False, "quantizations": ["fp8"]},
    "deepseek/deepseek-v4-pro": {"order": ["DeepInfra"], "allow_fallbacks": False, "quantizations": ["fp8"]},
    "qwen/qwen3.8-flash": {"order": ["Alibaba"], "allow_fallbacks": False},
    "qwen/qwen4-max": {"order": ["Alibaba"], "allow_fallbacks": False},
    # Gemini: same model on either Google host, but a switch breaks the cache -- prefer AI Studio
    "google/gemini-3.8-flash": {"order": ["Google AI Studio"], "allow_fallbacks": True},
    "google/gemini-4-hydrogen": {"order": ["Google AI Studio"], "allow_fallbacks": True},
    # run-3 candidates: one full-precision host each
    "nvidia/nemotron-3-ultra-550b-a55b": {"order": ["CoreWeave"], "allow_fallbacks": False, "quantizations": ["bf16"]},
    "openai/gpt-oss-120b": {"order": ["DeepInfra"], "allow_fallbacks": False, "quantizations": ["bf16"]},
    "meta-llama/llama-4-maverick": {"order": ["Parasail"], "allow_fallbacks": False, "quantizations": ["fp8"]},
    "mistralai/mistral-large-4-0": {"order": ["Mistral"], "allow_fallbacks": False},
}
# Output cap per model: you pay only for tokens produced, so each model gets its own
# maximum (reasoning can use 25k+ tokens even on a short story). Gemini 3.8 Flash's hard cap is 65,536.
MODEL_MAX_TOKENS = {"google/gemini-3.8-flash": 65536, "meta-llama/llama-4-maverick": 32768}
DEFAULT_MODEL_MAX_TOKENS = 128000


def model_max_tokens(model: str, override: int = None) -> int:
    cap = next((v for k, v in MODEL_MAX_TOKENS.items() if model.startswith(k)), DEFAULT_MODEL_MAX_TOKENS)
    return min(override, cap) if override else cap
TEMPERATURE = 0.0          # ignored by models that don't take it (current Claude and GPT-6 models)
REASONING_EFFORT = "medium"  # sent to every model; ignored by models without the setting (Qwen3.8 Flash)
SEED = 62                  # best-effort repeatability where supported
MAX_TOKENS = 32000
MAX_ATTEMPTS = 5   # with waits of 15, 30, 45, 60 s -- rides out short upstream timeouts (504s)
REQUEST_TIMEOUT_S = 900
CALL_WALL_CAP_S = 30 * 60  # per attempt (user, 2026-12-03); slowest non-DeepSeek flagship story ~7 min
# per-model exceptions, keyed by OpenRouter ID prefix: DeepSeek V4 Pro's longest stories (113, 175, 186)
# are expected at 17-22 min and ran up to ~1.9x slower between identical calls in tests
MODEL_WALL_CAP_S = {"deepseek/deepseek-v4-pro": 45 * 60}


def wall_cap_s(model: str) -> int:
    return next((v for k, v in MODEL_WALL_CAP_S.items() if model.startswith(k)), CALL_WALL_CAP_S)

HEADER = ["Sourced Statement", "Type of Source", "Name of Source",
          "Title of Source", "Source Descriptors", "Source Justification"]
EMPTY_FIELD = {"null": "null", "blank": ""}
LOG_FIELDS = ["ts", "model", "run", "story", "status", "rows", "issues", "finish_reason",
              "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "reasoning_effort", "seed", "cost_usd", "seconds", "served_model",
              "provider", "system_sha", "user_sha", "max_tokens", "body_chars", "warnings", "error"]
# Type of Source values the prompt allows: the six types + Unresolved (step 2).
# Anything else is kept as written and listed in the row-issues file.
VALID_TYPES = {"named person", "named organization", "document", "anonymous source",
               "unnamed person", "unnamed group of people", "unresolved"}
TRUNCATED_REASONS = {"length", "max_tokens"}
ISSUE_FIELDS = ["row_in_table", "issue", "n_fields"] + HEADER + ["raw"]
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


HEADER_RULE = "=" * 50
LEGACY_HEADER_FIELD = re.compile(r'^(Headline|Subtitle|Date|Publisher):', re.M)


def article_body(text: str) -> str:
    """The article's title + body for the model, without the metadata header.
    Copied from v10-extract-multiple-LLMs.py (commit dd20242, item 69): GT
    annotates the body only -- scrollytelling panels count as body; subtitles,
    summary bullets, graphics and photo captions don't. Handles both header
    formats in extracted_articles_boilerplate/: the "=====" block with Title:/
    Author:/... fields, and the older Headline:/Subtitle:/Date:/Publisher:
    block (GT-2026 stories) ended by the first blank line. Any other file is
    sent as it is."""
    text = text.lstrip('﻿')
    title = ''
    if text.startswith(HEADER_RULE) and text.count(HEADER_RULE) >= 2:
        _, header, body = text.split(HEADER_RULE, 2)
        match = re.search(r'^Title:\s*(.*)$', header, re.M)
        title = match.group(1).strip() if match else ''
    elif LEGACY_HEADER_FIELD.match(text):
        header, _, body = text.partition('\n\n')
        match = re.search(r'^Headline:\s*(.*)$', header, re.M)
        title = match.group(1).strip() if match else ''
    else:
        body = text
    body = body.strip()
    # Many bodies already open with the headline; don't repeat it
    squash = lambda s: re.sub(r'\W+', '', s).lower()
    if title and not squash(body[:len(title) + 40]).startswith(squash(title)[:40]):
        body = f"{title}\n\n{body}"
    return body


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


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
    size = {a.path: len(article_body(read(a.path))) for a in articles}
    if cfg.min_chars is not None:
        articles = [a for a in articles if size[a.path] >= cfg.min_chars]
    if cfg.max_chars is not None:
        articles = [a for a in articles if size[a.path] <= cfg.max_chars]
    if cfg.order in ("shortest", "longest"):
        articles.sort(key=lambda a: size[a.path], reverse=cfg.order == "longest")
    if not articles:
        raise FileNotFoundError("no articles left after --min-chars/--max-chars")
    labels = [a.label for a in articles]
    dupes = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dupes:
        raise ValueError(f"several articles share an output label: {dupes}")
    return articles


# ---------------------------------------------------------------- prompts

def api_user_prompt(text: str, name: str = "user prompt") -> str:
    """The user prompt ready for the API: file-attachment wording swapped for a
    code block (if present), %s placeholder removed."""
    text = text.replace("\r\n", "\n")
    if any(marker in text for marker in ATTACHMENT_MARKERS):
        for old, new in API_SWAPS:
            if text.count(old) != 1:
                raise ValueError(f"{name}: asks for an output.csv file but this sentence appears "
                                 f"{text.count(old)} times (expected once) -- update API_SWAPS in "
                                 f"run_v62.py:\n  {old[:90]}...")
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


# ---------------------------------------------------------------- few-shot

class FewShot(NamedTuple):
    path: str
    n_single: int
    n_full: int
    empty: str        # "null" or "blank"
    messages: tuple   # example user/assistant turns, in send order


def resolve_bank_path(path: str) -> str:
    """The bank as given, else the same file name inside few_shot_examples/."""
    if os.path.isfile(path):
        return os.path.abspath(path)
    in_dir = os.path.join(FEW_SHOT_DIR, path)
    if os.path.isfile(in_dir):
        return in_dir
    raise FileNotFoundError(f"few-shot bank not found: {path} (also looked in {FEW_SHOT_DIR})")


def example_csv(rows: list, empty: str) -> str:
    """An example's correct annotation as the CSV the prompt asks for: exact
    header, every field quoted, empty fields as null (or blank)."""
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(HEADER)
    for r in rows:
        writer.writerow([EMPTY_FIELD[empty] if r[f] is None else r[f] for f in HEADER])
    return buf.getvalue()


def validate_bank(bank: dict, name: str) -> list:
    """The bank's examples, after checking it has the 6-column schema and every
    example has an excerpt and a complete correct annotation."""
    if bank.get("csv_field_order") != HEADER:
        raise ValueError(f"{name}: csv_field_order must be {HEADER}, got {bank.get('csv_field_order')}")
    examples = bank.get("examples") or []
    if not examples:
        raise ValueError(f"{name}: no examples")
    for i, ex in enumerate(examples):
        eid = ex.get("example_id", f"#{i}")
        if not (ex.get("article_excerpt") or "").strip():
            raise ValueError(f"{name}: example {eid} has no article_excerpt")
        rows = ex.get("correct_annotation") or []
        if not rows:
            raise ValueError(f"{name}: example {eid} has no correct_annotation rows")
        for r in rows:
            missing = [f for f in HEADER if f not in r]
            if missing:
                raise ValueError(f"{name}: example {eid} row is missing {missing}")
    return examples


def load_few_shot(path: str, empty: str = "null") -> FewShot:
    """Read a bank once and build its example turns. Raises on a bad bank."""
    path = resolve_bank_path(path)
    with open(path, encoding="utf-8") as f:
        examples = validate_bank(json.load(f), os.path.basename(path))
    single = [e for e in examples if not (e.get("source") or {}).get("full_story_example")]
    full = [e for e in examples if (e.get("source") or {}).get("full_story_example")]
    ordered = [(e, False) for e in single] + [(e, True) for e in full]
    turns = []
    for i, (ex, is_full) in enumerate(ordered):
        excerpt = ("Article:\n" if is_full else "") + ex["article_excerpt"]
        answer = example_csv(ex["correct_annotation"], empty)
        turns.append({"role": "user", "content": excerpt})
        if i == len(ordered) - 1:  # one cache breakpoint at the end of the shared prefix
            turns.append({"role": "assistant", "content": [
                {"type": "text", "text": answer, "cache_control": {"type": "ephemeral"}}]})
        else:
            turns.append({"role": "assistant", "content": answer})
    return FewShot(path, len(single), len(full), empty, tuple(turns))


def build_messages(prompts: Prompts, article_file: str, few_shot: FewShot = None, model: str = "") -> list:
    """System prompt, any few-shot turns, then the user prompt + article. For models that
    cache only at explicit breakpoints, the system prompt and the fixed user-prompt text are
    marked as cacheable blocks and the article follows as its own block (same text sent)."""
    examples = list(few_shot.messages) if few_shot else []
    fixed, article = prompts.user + "\n\nArticle:\n", article_body(read(article_file))
    if model.startswith(EXPLICIT_CACHE_PREFIXES):
        mark = {"cache_control": {"type": "ephemeral"}}
        system = [{"type": "text", "text": prompts.system, **mark}]
        user = [{"type": "text", "text": fixed, **mark}, {"type": "text", "text": article}]
    else:
        system, user = prompts.system, fixed + article
    return [{"role": "system", "content": system}] + examples + [{"role": "user", "content": user}]


def message_text(message: dict) -> str:
    content = message["content"]
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


# ---------------------------------------------------------------- API

def request_body(model: str, messages: list, max_tokens: int = MAX_TOKENS) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "max_tokens": max_tokens,
        "reasoning": {"exclude": True, "effort": REASONING_EFFORT},
        "usage": {"include": True},
    }
    if model in PROVIDER_PIN:
        body["provider"] = PROVIDER_PIN[model]
    return body


def call(api_key: str, model: str, messages: list, max_tokens: int = MAX_TOKENS, label: str = "") -> tuple:
    """POST to OpenRouter with retries. Returns (text, usage, seconds, meta),
    meta = finish_reason and the model/provider OpenRouter actually served."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last = None
    timeouts = 0
    cap = wall_cap_s(model)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            t0 = time.time()
            # stream the body so a wall-clock cap can be enforced: OpenRouter sends keep-alive
            # bytes while a model works, so the read timeout alone never fires on a hung call
            # (seen 2026-12-03: Qwen3.8 Flash on story 160, 26+ min with no result)
            with requests.post(OPENROUTER_URL, headers=headers, json=request_body(model, messages, max_tokens),
                               timeout=REQUEST_TIMEOUT_S, stream=True) as r:
                r.raise_for_status()
                chunks = []
                for chunk in r.iter_content(chunk_size=8192):
                    chunks.append(chunk)
                    if time.time() - t0 > cap:
                        raise TimeoutError(f"no complete response after {cap // 60} min (wall-clock cap)")
            data = json.loads(b"".join(chunks).decode("utf-8"))
            if "error" in data and not data.get("choices"):
                raise ValueError(str(data["error"]))
            text = data["choices"][0]["message"]["content"] or ""
            if len(text.strip()) < 10:
                raise ValueError("response too short (finish_reason=%s)" % data["choices"][0].get("finish_reason"))
            choice = data["choices"][0]
            # a provider error mid-stream ends the response with finish_reason "error"
            # (seen 2026-12-03: Qwen3.8 Flash cut off mid-row, $0): partial table, so
            # retry like any other failure instead of saving it as ok
            if choice.get("finish_reason") == "error":
                raise ValueError("provider error mid-response (finish_reason=error)")
            # OpenRouter normalizes finish_reason ("stop", "length", ...); the
            # provider's own value is native_finish_reason
            meta = {"finish_reason": choice.get("finish_reason") or choice.get("native_finish_reason") or "",
                    "served_model": data.get("model") or "", "provider": data.get("provider") or ""}
            return text, data.get("usage") or {}, time.time() - t0, meta
        except Exception as e:  # noqa: BLE001 -- any failure is retried, then reported
            last = e
            print(f"    {label + ' ' if label else ''}attempt {attempt}/{MAX_ATTEMPTS} failed: {e}", flush=True)
            if "402" in str(e):  # out of credit: retrying won't help
                break
            if isinstance(e, TimeoutError):  # wall-clock cap: a second hang ends the call
                timeouts += 1
                if timeouts >= 2:
                    break
            if attempt < MAX_ATTEMPTS:
                time.sleep(15 * attempt)
    raise RuntimeError(f"call failed: {last}")


# ---------------------------------------------------------------- output

def extract_csv_rows(response_text: str) -> tuple:
    """Pull the 6-column table out of a response (fenced or bare).
    Returns (rows or None, warnings, issues). A row that isn't 6 fields is
    not kept but no longer stops the parser (R4): it goes to `issues` with
    its raw text, and parsing continues. A row whose Type of Source is not
    one of VALID_TYPES is kept as written and also listed in `issues` (R5)."""
    text = response_text.replace("\r\n", "\n")
    blocks = re.findall(r"```(?:csv)?\s*\n(.*?)\n?```", text, flags=re.DOTALL)
    for b in blocks:
        if "Sourced Statement" in b:
            text = b
            break
    else:
        text = blocks[0] if blocks else re.sub(r"```(?:csv)?", "", text)
    rows, warnings, issues = [], [], []
    m = re.search(r'^\s*"?Sourced Statement"?\s*,', text, flags=re.MULTILINE)
    if m:
        body, skip_first = text[m.start():].strip(), True
    else:
        # (2026-12-03) a table without its header line: accept it if its rows have 6 fields
        body, skip_first = text.strip(), False
        probe = [r for r in csv.reader(io.StringIO(body), skipinitialspace=True) if any(f.strip() for f in r)]
        if not probe or sum(len(r) == len(HEADER) for r in probe) < max(1, len(probe) // 2):
            return None, ["no CSV header found"], []
        warnings.append("no CSV header line; table read without it")
    # skipinitialspace (2026-12-03): models that write '", "' between fields (GPT-6 Luna) produce
    # valid CSV that is read wrongly without it -- quoted fields split at their inner commas.
    for i, row in enumerate(csv.reader(io.StringIO(body), skipinitialspace=True)):
        if (skip_first and i == 0) or not any(f.strip() for f in row):
            continue
        if len(row) != len(HEADER):
            issues.append({"row_in_table": i, "issue": f"{len(row)} fields, not {len(HEADER)}",
                           "n_fields": len(row), "raw": " || ".join(row)})
            continue
        rows.append(row)
        type_value = row[1].strip()
        if type_value.lower() not in VALID_TYPES:
            issues.append({"row_in_table": i, "n_fields": len(row),
                           "issue": "blank Type of Source" if not type_value
                           else f"Type of Source not one of the six or Unresolved: {type_value!r}",
                           **dict(zip(HEADER, row))})
    bad = sum(1 for x in issues if x["issue"].endswith(f"not {len(HEADER)}"))
    if bad:
        warnings.append(f"{bad} malformed row(s) set aside")
    off = len(issues) - bad
    if off:
        warnings.append(f"{off} row(s) with an off-list Type of Source")
    return rows, warnings, issues


def write_issues(base: str, issues: list) -> None:
    """Write (or remove) the row-issues side file for one story x model."""
    path = base + "_row_issues.csv"
    if not issues:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ISSUE_FIELDS, extrasaction="ignore", quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(issues)


def reparse_raw(base: str) -> tuple:
    """Re-read a saved raw response with the current parser and rewrite its .csv and
    row-issues file (no API call). Not for TRUNCATED responses. Returns (rows, warnings, issues)."""
    rows, warnings, issues = extract_csv_rows(read(base + "_raw.txt"))
    if rows:
        write_csv(base + ".csv", rows)
    write_issues(base, issues)
    return rows, warnings, issues


def write_csv(path: str, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(HEADER)
        w.writerows(rows)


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
    if os.path.exists(base + "_raw.txt") and not os.path.exists(base + "_TRUNCATED.csv"):
        # a saved response that gave no rows before (e.g. no header line): try the current parser
        # on it first -- no API call, and no second, different answer from the model
        rows, warnings, issues = reparse_raw(base)
        if rows:
            log_usage(cfg.out_root, {"ts": datetime.now(timezone.utc).isoformat(), "model": tag, "run": run,
                                     "story": art.story, "status": "ok", "rows": len(rows), "issues": len(issues),
                                     "cost_usd": 0, "warnings": "; ".join(["reparsed from saved raw response, no API call"] + warnings)})
            print(f"  {who} ok {len(rows)} rows | reparsed from saved response (no API call)", flush=True)
            return
    if not budget.can_start():
        print(f"  {who} skipped: budget cap ${budget.cap:.2f} reached", flush=True)
        return
    max_tokens = model_max_tokens(MODELS[tag], cfg.max_tokens)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "model": tag, "run": run, "story": art.story,
           "system_sha": short_hash(cfg.prompts.system), "user_sha": short_hash(cfg.prompts.user),
           "max_tokens": max_tokens, "reasoning_effort": REASONING_EFFORT, "seed": SEED, "body_chars": len(article_body(read(art.path)))}
    try:
        text, usage, secs, meta = call(api_key, MODELS[tag], build_messages(cfg.prompts, art.path, cfg.few_shot_bank, MODELS[tag]),
                                       max_tokens, who)
    except RuntimeError as e:
        print(f"  {who} FAILED: {e}", flush=True)
        log_usage(cfg.out_root, {**rec, "status": "FAILED", "error": str(e)[:200]})
        return
    rows, warnings, issues = extract_csv_rows(text)
    with open(base + "_raw.txt", "w", encoding="utf-8") as f:
        f.write(text)
    truncated = meta["finish_reason"] in TRUNCATED_REASONS
    if truncated:
        # R3/R7: a cut-off table is kept for inspection but not as the .csv,
        # so a resumed run retries this story instead of skipping it
        warnings.insert(0, f"TRUNCATED at max_tokens={max_tokens}")
        if rows:
            write_csv(base + "_TRUNCATED.csv", rows)
    elif rows:
        write_csv(base + ".csv", rows)
    write_issues(base, issues)
    status = "TRUNCATED" if truncated else ("ok" if rows else "NO_ROWS")
    cost = usage.get("cost") or 0.0
    spent = budget.add(cost)
    log_usage(cfg.out_root, {**rec, **meta, "status": status, "rows": len(rows or []), "issues": len(issues),
                             "prompt_tokens": usage.get("prompt_tokens"),
                             "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                             "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                             "completion_tokens": usage.get("completion_tokens"),
                             "cost_usd": cost, "seconds": round(secs, 1),
                             "warnings": "; ".join(warnings)})
    print(f"  {who} {status} {len(rows or [])} rows | finish={meta['finish_reason']} | ${cost:.4f} | "
          f"{secs:.0f}s | total ${spent:.2f}" + (f" | {'; '.join(warnings)}" if warnings else ""), flush=True)


def run_model(api_key: str, cfg: argparse.Namespace, tag: str, articles: list, budget: Budget) -> None:
    jobs = [(run, a) for run in cfg.runs for a in articles if f"{tag}:{a.story}" not in cfg.skip]
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        for future in [pool.submit(run_one, api_key, cfg, tag, run, a, budget) for run, a in jobs]:
            future.result()


def dry_run(cfg: argparse.Namespace, articles: list) -> None:
    for a in articles:
        messages = build_messages(cfg.prompts, a.path, cfg.few_shot_bank)
        chars = sum(len(message_text(m)) for m in messages)
        body = len(article_body(read(a.path)))
        print(f"  {a.label}: {len(messages)} messages, {chars:,} chars (~{chars // 4:,} tokens), "
              f"body {body:,} chars  <- {a.path}")


def describe_setup(cfg: argparse.Namespace) -> str:
    lines = [f"prompts ({cfg.prompts.version}):",
             f"  system: {cfg.prompts.system_path}",
             f"  user:   {cfg.prompts.user_path}"]
    fs = cfg.few_shot_bank
    lines.append(f"few-shot: {fs.path} ({fs.n_single} single-passage + {fs.n_full} full-story examples, "
                 f"empty fields as {fs.empty})" if fs else "few-shot: none (zero-shot)")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extraction runner: articles x models over OpenRouter")
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--stories", nargs="+", type=int, help="story numbers, read from --text-dir/{N}-*.txt")
    pick.add_argument("--files", nargs="+", help="article .txt files at any path")
    pick.add_argument("--all", action="store_true", help="every {N}-*.txt in --text-dir")
    ap.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION,
                    help="picks new_prompts/system_prompt_{V}.txt and user_prompt_{V}_csv.txt; "
                         "also the output file suffix (default %(default)s)")
    ap.add_argument("--system-prompt", help="system prompt file (overrides --prompt-version's)")
    ap.add_argument("--user-prompt", help="user prompt file (overrides --prompt-version's)")
    ap.add_argument("--few-shot", metavar="BANK.json",
                    help="examples bank for few-shot (a bare name is also looked up in few_shot_examples/); "
                         "default: zero-shot")
    ap.add_argument("--few-shot-empty", choices=sorted(EMPTY_FIELD), default="null",
                    help="how empty fields appear in the example answers (default %(default)s)")
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS),
                    help="model tags (default: every model in --tier, or all models)")
    ap.add_argument("--tier", choices=sorted(MODEL_TIERS), help="run every model of one tier (small / flagship)")
    ap.add_argument("--runs", nargs="+", type=int, default=[1])
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="optional lower output cap per call (default: each model's own maximum -- 128000, "
                         "Gemini 65536; you pay only for tokens produced)")
    ap.add_argument("--order", choices=["number", "shortest", "longest"], default="number",
                    help="article order by body length (default: by story number)")
    ap.add_argument("--min-chars", type=int, help="only articles whose body is at least this many characters")
    ap.add_argument("--max-chars", type=int, help="only articles whose body is at most this many characters")
    ap.add_argument("--text-dir", default=DEFAULT_TEXT_DIR)
    ap.add_argument("--out-root", help="default: llm_results/{V}_benchmark, or "
                                       "llm_results/{V}_fewshot_{bank} with --few-shot")
    ap.add_argument("--skip", nargs="*", default=[], help="model:story pairs not to run, e.g. qwen3-7-max:206")
    ap.add_argument("--workers", type=int, default=3, help="concurrent calls per model")
    ap.add_argument("--budget", type=float, help="hard spend cap in USD for this invocation (required unless --dry-run)")
    ap.add_argument("--reserve", type=float, default=None,
                    help="worst-case cost of one call; no call starts unless spent + reserve <= budget")
    ap.add_argument("--dry-run", action="store_true", help="check inputs and print payload sizes; no API calls")
    ap.add_argument("--reparse", action="store_true",
                    help="rebuild every .csv / _row_issues.csv under --out-root from the saved _raw.txt responses with the "
                         "current parser (no API calls; TRUNCATED responses left alone); logs to reparse_log.csv")
    ap.add_argument("--missing", action="store_true",
                    help="print how many model x story x run CSVs of this selection don't exist yet (MISSING n); no API calls")
    cfg = ap.parse_args()
    if cfg.models and cfg.tier:
        ap.error("use --models or --tier, not both")
    cfg.models = cfg.models or (sorted(MODEL_TIERS[cfg.tier]) if cfg.tier else sorted(MODELS))
    if cfg.reserve is None:  # worst-case cost of one call: $0.50, or $1.50 when a flagship model is in the run
        cfg.reserve = 1.50 if set(cfg.models) & (set(MODEL_TIERS["flagship"]) | set(MODEL_TIERS["candidates"])) else 0.50
    if not (cfg.dry_run or cfg.missing or cfg.reparse) and cfg.budget is None:
        ap.error("--budget is required unless --dry-run")
    if not PROMPT_VERSION_RE.match(cfg.prompt_version):
        ap.error(f"--prompt-version must look like v61 or v60sj, got {cfg.prompt_version!r}")
    if not cfg.out_root:
        folder = f"{cfg.prompt_version}_benchmark"
        if cfg.few_shot:
            folder = f"{cfg.prompt_version}_fewshot_{os.path.splitext(os.path.basename(cfg.few_shot))[0]}"
        cfg.out_root = os.path.join(HERE, "llm_results", folder)
    return cfg


def reparse_all(out_root: str) -> None:
    """--reparse: rebuild each story x model .csv and row-issues file from its saved raw response."""
    log = os.path.join(out_root, "reparse_log.csv")
    fields = ["ts", "file", "rows_before", "rows_after", "issues_before", "issues_after", "warnings"]
    # CSV rows, not physical lines (fields can contain line breaks)
    count = lambda p: len(list(csv.DictReader(open(p, encoding="utf-8", newline="")))) if os.path.exists(p) else 0
    tot = {"files": 0, "rows_before": 0, "rows_after": 0, "issues_before": 0, "issues_after": 0, "skipped_truncated": 0}
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for raw in sorted(glob.glob(os.path.join(out_root, "run*", "*_raw.txt"))):
            base = raw[:-len("_raw.txt")]
            if os.path.exists(base + "_TRUNCATED.csv"):
                tot["skipped_truncated"] += 1
                continue
            rb, ib = count(base + ".csv"), count(base + "_row_issues.csv")
            rows, warnings, issues = reparse_raw(base)
            ra, ia = len(rows or []), len(issues)
            for k, v in (("files", 1), ("rows_before", rb), ("rows_after", ra), ("issues_before", ib), ("issues_after", ia)):
                tot[k] += v
            if (rb, ib) != (ra, ia):
                w.writerow({"ts": datetime.now(timezone.utc).isoformat(), "file": os.path.relpath(base, out_root),
                            "rows_before": rb, "rows_after": ra, "issues_before": ib, "issues_after": ia,
                            "warnings": "; ".join(warnings)})
    print("reparsed %(files)d responses: rows %(rows_before)d -> %(rows_after)d, row issues %(issues_before)d -> "
          "%(issues_after)d (TRUNCATED left alone: %(skipped_truncated)d); changes in reparse_log.csv" % tot)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = parse_args()
    if cfg.reparse:
        reparse_all(cfg.out_root)
        return
    try:  # fail fast on bad input before spending anything
        cfg.prompts = load_prompts(cfg.prompt_version, cfg.system_prompt, cfg.user_prompt)
        cfg.few_shot_bank = load_few_shot(cfg.few_shot, cfg.few_shot_empty) if cfg.few_shot else None
        articles = resolve_articles(cfg)
    except (FileNotFoundError, ValueError) as e:
        if cfg.missing and "no articles left" in str(e):  # an empty stage (e.g. no long stories selected)
            print("MISSING 0")
            return
        sys.exit(f"error: {e}")
    print(describe_setup(cfg), flush=True)
    if cfg.missing:
        n = sum(not os.path.exists(os.path.join(cfg.out_root, f"run{run}", f"{a.label}_{tag}_{cfg.prompts.version}.csv"))
                for tag in cfg.models for run in cfg.runs for a in articles if f"{tag}:{a.story}" not in cfg.skip)
        print(f"MISSING {n}")
        return
    if cfg.dry_run:
        dry_run(cfg, articles)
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
