# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

Benchmarks multiple LLMs on journalistic source annotation: given a news article, models identify sourced statements and classify each source by type (Named Person, Named Organization, Anonymous Source, Documents, etc.), along with name, title, and justification. LLM output is compared to human-annotated ground truth using fuzzy/semantic matching to produce precision/recall/F1 metrics.

## Environment Setup

```bash
conda create --name llm-news python=3.10 -y
conda activate llm-news
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```

**API key:** `run_v62.py` reads `OPENROUTER_API_KEY` from `.env` in the repo root or the environment (the legacy v10 script also reads `openrouter_key.txt`). All LLM calls go through OpenRouter. Never commit a key file.

## Key Commands

```bash
# v62 benchmark (current) -- full reference in README.md
python run_v62.py --stories 54 58 --dry-run                               # check prompts/inputs, no API calls
python run_v62.py --stories 54 58 --models sonnet-5-5 --budget 2          # small run
python run_v62.py --tier small --all --max-chars 15000 --order shortest --budget 30   # benchmark: see BENCHMARK_RUN_v62.md
python run_v62.py --tier small --all --min-chars 15001 --budget 15                    # (then --tier flagship; variance runs)
python eval_v62.py --pred-glob "llm_results/v62_benchmark/run1/story*_v62.csv"
# run_v62.py reads OPENROUTER_API_KEY from .env or the environment; prompts new_prompts/*_v62*, changelog new_prompts/v62-changelog.md

# Inter-coder reliability between two human annotators
# (needs inter_coder_reliability/requirements.txt installed too -- see inter_coder_reliability/CLAUDE.md
# for architecture and inter_coder_reliability/readme.md for full methodology, worked examples, and
# Gwet's AC1 as an alternative measure for Type of Source)
python inter_coder_reliability/v13all-icrclaude.py <csv1> <csv2>

# Legacy (v40-v55): v10 extraction and the old evaluator
python v10-extract-multiple-LLMs.py -m all -pv v55 -t 3
python eval_multi_llm_article.py   # edit main() first
```

## Pipeline Architecture (v62)

README.md is the full reference (files, options, outputs, logs, redos, the two-stage benchmark run, the identity self-test); keep it in step with any change to the runner or evaluator.

**Step 1 -- Extraction** (`run_v62.py`, renamed from `run_v61.py` 2026-12-02): sends title + body (`article_body()` drops the metadata header) of `extracted_articles_boilerplate/{N}-*.txt` to each model in its `MODELS` dict via OpenRouter, with `new_prompts/system_prompt_v62.txt` + `user_prompt_v62_csv.txt` (temperature 0, zero-shot), parses the CSV table, and writes `llm_results/v62_benchmark/run{R}/story{NN}_{model}_v62.csv` plus `_raw.txt`, `_TRUNCATED.csv`, `_row_issues.csv` and `usage_log.csv`. Resumes by skipping stories that already have a `.csv`.

**Step 2 -- Evaluation** (`eval_v62.py`, renamed from `eval_multi_llm_article_v2.py`, + `v62_scoring.py` + `sj_eval/`): reads the GT from `benchmarking/GT data/GT-2026` + `GT-II` (and `parked-not-defined-rows.csv`, paired but never scored; `story-tags.csv` for breakouts). Statements paired by sentence overlap; Type with Unresolved/Missing/Unmapped buckets; Name on named rows; lexical Title (strict/soft); SD strict/soft; SJ by token F1 (pass >= 0.5) with precision and copies. Prints the v62 table, tag breakouts and a legacy table (no legacy SJ). Identity (GT vs GT) = 100% on all 165 stories (2026-12-02).

## Configuration (legacy evaluator)

`configure.py` — controls matching in the eval script:
```python
match_method = "fuzz_split"   # Options: "fuzz", "fuzz_split", "semantic", "semantic_split"
match_threshold = { "fuzz_split": 70, "semantic_split": 0.7, ... }
```

`fuzz_split` (default) splits statements at sentence/comma boundaries before fuzzy-matching — more forgiving than whole-string comparison.

## Source Type Taxonomy

The six source types defined in the system prompt (v55):
- **Named Person** — a named individual directly quoted or paraphrased
- **Named Organization** — a named org, including when an unnamed spokesperson/official of a named org is cited
- **Document** — an authentic, publicly accessible document used directly as a source
- **Anonymous Source** — a person known to the reporter but granted anonymity
- **Unnamed Person** — an individual referenced without a name and no anonymity granted (e.g. "a police officer said…")
- **Unnamed Group of People** — a group the reporter witnessed or accessed (e.g. "protestors said…", "teachers chanted…")

`SourceTypeMapping` in `eval_multi_llm_article.py` normalizes the many variant strings LLMs may return (e.g. "named person sources", "anonymous_groups") to internal canonical keys used during evaluation.

`inter_coder_reliability/v13all-icrclaude.py` independently canonicalizes this same taxonomy for its own purposes (`TYPE_OF_SOURCE_VARIANTS`), built from a scan of human-annotated typos/casing/legacy naming across the ICR CSVs and `benchmarking/GT data/rev2025/`. This mapping is deliberately separate from `SourceTypeMapping` above — different data sources (human annotation vs. LLM output) tend to produce different variant strings, so fixing one mapping doesn't fix the other. See `inter_coder_reliability/readme.md`'s "Why `Type of Source` isn't fuzzy or semantic" section for why.

**v59 schema in development (this branch):** adds a 6th CSV column, `Source Descriptors`, plus a narrower Anonymous Source vs. Unnamed Person boundary. See `development-of-v59.md` at the repo root for the full design reasoning (the credentialing/non-credentialing test, the atomic-word rule, why the Anonymous Source boundary is deliberately narrow and should not be loosened, and the GT migration punchlist) — the canonical prompt text itself lives in `system_prompt_v59.txt`/`.md` and `user_prompt_v59_csv.txt`/`.md` once those are added; where they disagree with `development-of-v59.md` on exact wording, the prompt files win.

## Directory Layout

```
extracted_articles_boilerplate/  # CANONICAL story texts: the 165 benchmark stories, {N}-{slug}.txt. Body + a
                          # metadata header ("boilerplate" = that header, which run_v62.py drops before sending;
                          # header templates differ between GT-I and GT-II files -- a consistency pass is on the
                          # punchlist). excluded_from_benchmark/ = stories not in the benchmark (list + texts).
                          # SITE_TEXT_CLEANUP_2026-12.md / REFLOW_2026-11.md = text cleanup reports.
extracted_articles/      # Legacy: stories 1-30, body only. Superseded -- kept for history.
2025_extracted_articles/ # Legacy: stories 35-43. Superseded.
2025_input_stories/      # Legacy TRANSIENT STAGING folder for v10 extraction only.
benchmarking/GT data/GT-2026/  # v62 benchmark GT, stories 1-43
benchmarking/GT data/GT-II/    # v62 benchmark GT, the other 122 stories (SZ's copy of double-coded stories)
benchmarking/GT data/parked-not-defined-rows.csv  # 3 parked rows (paired, never scored)
benchmarking/GT data/story-tags.csv               # per-story tags for score breakouts
benchmarking/GT data/    # also the legacy (pre-v59) GT CSVs and rev2025/
benchmarking/metrics/    # Evaluation output (CSVs + plots)
new_prompts/             # Versioned prompts (system_prompt_vXX.txt, user_prompt_vXX.txt)
llm_results/             # All extraction run outputs
inter_coder_reliability/ # ICR analysis; 2026/ = AV's copies of the 12 double-coded stories (+ 67)
```

## Prompt Versioning

**v62 (current, 2026-12-02):** `new_prompts/system_prompt_v62.txt`/`.md` and `user_prompt_v62_csv.txt`/`.md`, built from v61 by `~/Documents/v62_build/build_v62_prompts.py` (exact-text replacements; stops if an anchor is missing); every change mapped to its `prompt-revision-list.md` item in `new_prompts/v62-changelog.md`. CSV output, 6 fields, `null` for empty fields, SJ parts joined with " | ".

Older prompts live in `new_prompts/` as `system_prompt_v{N}.txt` / `user_prompt_v{N}.txt` (v40-v55 for the legacy v10 pipeline, which branches at v50: v50+ expects a flat `Sourcing Table` JSON array, pre-v50 nested source-type keys).

**v61 (built 2026-11-06, the v59 git branch):** `system_prompt_v61.txt`/`.md` and `user_prompt_v61_csv.txt`/`.md`, built from v60sj plus the v61 items in `prompt-revision-list.md` (6-field schema with Source Descriptors). Note: `v10-extract-multiple-LLMs.py` can't load it as-is (it expects `user_prompt_{version}.txt` and an integer version) -- see `development-of-v59.md` punchlist item 24.

**v59 (this branch, in development):** adds the `Source Descriptors` field described above — see `development-of-v59.md` for the design background. `system_prompt_v59.txt`/`.md` and `user_prompt_v59_csv.txt`/`.md` are the canonical prompt files once added to `new_prompts/`; extraction/eval script changes to handle the new 6-field schema are still pending (tracked in `development-of-v59.md`'s migration punchlist).

## Models

The v62 benchmark models are set in `MODELS` at the top of `run_v62.py` (selection: `development-of-v59.md` item 80, A6). The table below is the legacy v10 list.

### Legacy v10 models (via OpenRouter)

| Provider | Models |
|---|---|
| anthropic | claude-3.5-sonnet, claude-3.7-sonnet, claude-3.7-sonnet:thinking, claude-sonnet-4 |
| google | gemini-2.5-pro, gemini-pro-1.5 |
| openai | gpt-4.1-mini, chatgpt-4o-latest, gpt-4.1 |
| meta | llama-4-maverick, llama-3.1-405b-instruct |
| nvidia | llama-3.1-nemotron-70b-instruct |
| deepseek | deepseek-r1-0528, deepseek-chat-v3-0324 |

To add a model, update the `MODELS` dict in `v10-extract-multiple-LLMs.py` using OpenRouter model IDs.

## Legacy pipeline details

### Pipeline (v40-v55): v10 extraction + eval_multi_llm_article.py

**Extraction** (`v10-extract-multiple-LLMs.py`):
- Reads `.txt` articles from `2025_input_stories/` — this is a **transient staging folder**, not a stable corpus store: `input_dir = "2025_input_stories"` is hardcoded (confirmed via git history to have always been the value, across every tracked and untracked script variant), and the workflow is to copy in whichever story/stories you want to run before invoking the script. It currently holds only a leftover subset from the last run. The stable, complete source for all 43 story texts is `extracted_articles_boilerplate/` (see Directory Layout below) — copy from there into `2025_input_stories/` before running extraction, don't treat the staging folder itself as the corpus.
- Loads `new_prompts/system_prompt_{version}.txt` and `new_prompts/user_prompt_{version}.txt`
- Sends each article to each model via OpenRouter (temperature=0.0)
- Parses JSON from response; saves `.json` + `.csv` per article/model
- Output tree: `llm_results/{prefix}_llm_results_{timestamp}/{model}/{article}/`
- Prompts v50+ use `save_json_and_csv()` (flat `Sourcing Table` array); pre-v50 use `orig_save_json_and_csv()` (nested by source type)

**Evaluation** (`eval_multi_llm_article.py`):
- Loads human ground truth CSVs from `benchmarking/GT data/`. Single header row; data columns are: `Sourced Statements`, `Type of Source`, `Name of Source`, `Title of Source`, `Source Justification`. For stories with both a base-folder file and a `rev2025/` revision, the `rev2025/` version supersedes the original and should be treated as canonical.
- Matches LLM sourced statements to GT statements via fuzzy/semantic scoring
- Computes per-article and aggregate precision/recall/F1 for type, name, title
- Saves metrics CSVs and comparison plots to `benchmarking/metrics/`
- **Requires manual edits** to `main()` to set `human_gt_dir`, `llm_base_dirs`, `output_dir`, `model_names`, and `valid_article_ids` before running
- A 2026-07-24 data fidelity review corrected a small number of `Source Justification` values that stated only the medium of contact (e.g. "said by email") rather than substantive justification — see commit `ae27e70` and `inter_coder_reliability/readme.md`'s data-quality-fix section for the same class of issue as found in the ICR CSVs
