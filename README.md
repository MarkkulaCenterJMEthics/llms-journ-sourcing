# Multi-LLM Journalistic Sourcing Benchmark

This project benchmarks Large Language Models (LLMs) on journalistic sourcing annotation. Given a news article, a model lists every **sourced statement** and, for each one, the source's **Type**, **Name**, **Title**, **Source Descriptors** and **Source Justification**. The model's table is scored against human-annotated ground truth (GT).

The current pipeline is **v62** (December 2026): `run_v62.py` (extraction) → `eval_v62.py` (scoring). Older pipelines are documented under [Legacy](#legacy-pipelines-v40v55-v59v61) at the end.

## Dataset

Stay tuned for dataset release and access information. The v62 ground truth and annotations will be released after a data ethics review (copyright, fair use of article text for research extraction and annotation, and which materials can be shared).

## Environment setup

```bash
conda create --name llm-news python=3.10 -y
conda activate llm-news
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
```

**API key:** `run_v62.py` reads `OPENROUTER_API_KEY` from a `.env` file in the repo root (a line `OPENROUTER_API_KEY=sk-or-...`) or from the environment. `.env` is git-ignored -- never commit a key. All model calls go through OpenRouter.

---

## The v62 pipeline

### Files

| Path | What it is |
|---|---|
| `run_v62.py` | Extraction runner: sends each article to each model over OpenRouter, saves the model's 6-column table as CSV. No scoring. (Renamed from `run_v61.py` on 2026-12-02.) |
| `eval_v62.py` | Evaluator: scores model CSVs against the GT. Prints the v62 table, per-tag breakouts and a legacy table. (Renamed from `eval_multi_llm_article_v2.py` on 2026-12-02.) |
| `v62_scoring.py` | The v62 scoring logic used by `eval_v62.py`: loading, statement pairing, Type/Name/Title/Descriptors rules. |
| `sj_eval/` | Source Justification scoring (token F1): Source, Placement, Concat, precision. |
| `new_prompts/system_prompt_v62.txt`, `new_prompts/user_prompt_v62_csv.txt` | The v62 prompts (`.md` copies are the same text, formatted). What changed from v61 and why: `new_prompts/v62-changelog.md`. |
| `extracted_articles_boilerplate/` | Story texts, `{N}-{slug}.txt`, 165 benchmark stories. A metadata header sits above the body; the runner sends only the title + body. `excluded_from_benchmark/` holds the list (and texts) of stories that are not part of the benchmark. |
| `benchmarking/GT data/GT-2026/` | GT for stories 1-43 (one CSV per story). |
| `benchmarking/GT data/GT-II/` | GT for the other 122 stories. For the 12 stories coded by two annotators, this folder holds SZ's copy; AV's copies are in `inter_coder_reliability/2026/`. |
| `benchmarking/GT data/parked-not-defined-rows.csv` | 3 GT rows whose source type the schema does not define yet. The evaluator pairs them but never scores them (see below). |
| `benchmarking/GT data/story-tags.csv` | Tags per story (genre, solidarity_initiative, locality, ...) for score breakouts. |
| `benchmarking/GT data/variance-subset.csv` | The 32 stories (~20% of GT rows, stratified) re-run as runs 2 and 3 to measure run-to-run variation. |
| `BENCHMARK_RUN_v62.md` | The benchmark run: sequence, budgets, checks, hand-back, and a prompt for running it from Claude Code. |
| `run_benchmark.sh` | Runs a whole tier (stage 1, stage 2, variance runs) with retries, keeps the Mac awake and starts the status watcher; start it with `nohup` (see `BENCHMARK_RUN_v62.md`). Re-running it resumes. |
| `run_status.py` | Live status of a run from `usage_log.csv` (stories done per model and run, failures, spend). `--watch 10 --push` pushes `STATUS.md` to the branch `run-status` every 10 minutes without touching the working tree; check it with `git fetch -q origin run-status && git show origin/run-status:STATUS.md`. |
| `development-of-v59.md` | Full decision log of the GT migration and prompt design (items 1-80). Item 80 is the launch punchlist. |
| `prompt-revision-list.md` | Every prompt rule decided during the migration; "Prospective (v62)" lists items 1-41. |

### Step 1 -- extraction: `run_v62.py`

```bash
# check prompts, inputs and payload sizes first -- no API calls, no cost
python run_v62.py --stories 54 58 --dry-run

# a small run: two stories, two models, $2 cap
python run_v62.py --stories 54 58 --models sonnet-5-5 gpt-6-1-sol --budget 2
```

Options:

| Option | Meaning |
|---|---|
| `--stories N ...` / `--files PATH ...` / `--all` | Which articles (one of the three is required). `--all` = every `{N}-*.txt` in `extracted_articles_boilerplate/` (the 165 benchmark stories). |
| `--tier small\|flagship` / `--models TAG ...` | A whole tier, or model tags (default: all models). The tiers and tags are in `MODEL_TIERS` at the top of `run_v62.py`: small = haiku-5-5, gpt-6-luna, gemini-3-8-flash, qwen3-8-flash, deepseek-v4-1-flash; flagship = sonnet-5-5, gpt-6-1-sol, gemini-4-hydrogen, qwen4-max, deepseek-v4-pro. |
| `--prompt-version V` | Default `v62`: `new_prompts/system_prompt_v62.txt` + `user_prompt_v62_csv.txt`. Also the output file suffix. |
| `--system-prompt PATH`, `--user-prompt PATH` | Use specific prompt files instead. |
| `--budget USD` | Hard spend cap for the invocation, all its models together (required unless `--dry-run`). A call only starts while spent + `--reserve` stays under the cap (reserve: $0.50, or $1.50 when a flagship model is in the run). |
| `--max-tokens N` | Optional lower output cap. Default: each model's own maximum (128,000; Gemini 3.8 Flash 65,536) -- you pay only for tokens produced, and reasoning can use 25k+ tokens even on a short story. |
| `--order number\|shortest\|longest`, `--min-chars N`, `--max-chars N` | Order and filter articles by body length (characters after the header is dropped). |
| `--runs R ...` | Run numbers (default `1`); each run writes to its own `run{R}/` folder. |
| `--workers N` | Concurrent calls per model (default 3). |
| `--skip MODEL:STORY ...` | Pairs not to run. |
| `--out-root PATH` | Default `llm_results/v62_benchmark/` (few-shot runs go to `llm_results/v62_fewshot_{bank}/`). |
| `--few-shot BANK.json` | Few-shot examples. **Not for the benchmark:** the banks in `few_shot_examples/` were written under v60 rules (they copy SJ onto later rows, which v62 forbids). The benchmark is zero-shot. |
| `--dry-run` | Check everything and print payload sizes; no API calls. |
| `--missing` | Print how many story x model x run CSVs of the selection don't exist yet (`MISSING n`); no API calls. |
| `--reparse` | Rebuild every `.csv` and `_row_issues.csv` under `--out-root` from the saved `_raw.txt` responses with the current parser (no API calls; TRUNCATED left alone; changes logged to `reparse_log.csv`). Use as `python run_v62.py --all --reparse`. Run it after each tier, before scoring. |

Settings for every call: temperature 0.0 (current Claude and GPT-6 models ignore it), seed 62 (where supported), reasoning effort `medium` (each model still decides how much to reason; reasoning tokens are logged), `reasoning: {"exclude": true}` (hides reasoning text), up to 5 attempts with 15-60 s waits. Open-weights models are pinned to one host so every call runs at the same precision: DeepSeek to DeepInfra (fp8), Qwen to Alibaba; Gemini prefers Google AI Studio but falls back to Google's other host (same model). Prompt caching: the system prompt and the fixed user prompt (~25k of ~32k input tokens) are sent as cacheable blocks to Claude, Qwen4 Max and Gemini; OpenAI and Qwen3.8 Flash cache automatically. In testing, caching hit reliably for Claude, OpenAI and Qwen, only some of the time for Gemini, and not for DeepSeek on its fp8 host; `cached_tokens` is logged. The user prompt's "downloadable CSV file" ending is swapped at load time for "print the CSV in a code block" (the API cannot attach files); if that wording ever changes, the runner stops before any spend.

What the model sees: the article's title and body only. `article_body()` drops the metadata header (Title/Author/Date/URL, or Headline/Subtitle/Date/Publisher) -- the GT annotates the body only.

**Outputs** (in `{out-root}/run{R}/`):

| File | Contents |
|---|---|
| `story{NN}_{model}_v62.csv` | The model's table: 6 quoted columns, `null` for empty fields. This is what the evaluator reads. |
| `story{NN}_{model}_v62_raw.txt` | The full model response, always saved. |
| `story{NN}_{model}_v62_TRUNCATED.csv` | Rows parsed from a response that hit `--max-tokens` (`finish_reason` = length). Not used for scoring. |
| `story{NN}_{model}_v62_row_issues.csv` | Rows set aside (not 6 fields, with the raw text) and rows kept but flagged (Type of Source blank or not one of the six types / Unresolved). |
| `{out-root}/usage_log.csv` | One line per call: time, model, run, story, status (`ok`, `TRUNCATED`, `NO_ROWS`, `FAILED`), rows, issues, finish_reason, prompt / cached / completion / reasoning tokens, reasoning effort, seed, cost, seconds, the model and provider OpenRouter actually served, a short hash of each prompt file, max_tokens, body length, warnings, error. |

**Resuming and redoing:** a story whose `.csv` exists is skipped, so an interrupted run resumes by re-running the same command. TRUNCATED, NO_ROWS and FAILED calls write no `.csv`, so the same command retries them; for TRUNCATED, raise `--max-tokens`. To redo a story that did produce a `.csv`, delete or move that file first.

### Step 2 -- scoring: `eval_v62.py`

```bash
python eval_v62.py --pred-glob "llm_results/v62_benchmark/run1/story*_v62.csv"
```

Options:

| Option | Meaning |
|---|---|
| `--pred-glob` | The model CSVs to score (required). Model and story come from the file name, `story{N}_{model}_v62.csv` (`--pred-regex` to change the pattern). |
| `--gt-dir DIR ...` | GT folders (default: `GT-2026` + `GT-II`). Each story must have exactly one GT file across them. |
| `--stories`, `--models` | Score only these. |
| `--sj-threshold` | Token F1 at which two SJ parts match (default 0.5). |
| `--sj-margin` | Named sources: how many of the source's statements an SJ may be off by and still count as placed (default 1). |
| `--parked`, `--tags`, `--min-cluster-rows` | The parked-rows file, the story-tags file, and the GT-row size below which a breakout cluster is marked "small n" (default 150). |
| `--no-legacy` | Skip the legacy table (faster). |
| `--out-dir`, `--tag` | Output folder (default `benchmarking/metrics/v62/`) and a filename suffix. |

**What it prints** (exact definitions and formulas: [Score reference](#score-reference)):

1. **v62 scores** per model, pooled over all of the model's rows:
   - *Statements:* recall (GT rows found), precision (model rows that match a GT row), coverage (share of each row's sentences matched). Statements are paired by **sentence overlap**: a GT row and a model row pair when they share at least one whole sentence (fuzzy >= 90); one-to-one, most shared sentences first, then by Name (for rows that repeat the same sentence for different sources). A model row that joins two GT statements, or splits one, is paired without penalty.
   - *Type:* exact, among the six types. Model rows typed `Unresolved`, blank (`Missing`) or with any other name (`Unmapped`) are counted, and "Untyped" = how many of those matched a GT statement.
   - *Name:* on rows where the GT has a Name (fuzzy > 80), plus how often the model adds a Name the GT doesn't have.
   - *Title:* lexical, two levels. Strict = same words in any order (after lowercasing, dropping articles and expanding CEO/Rep./Sen./Gov. etc.) and the same status word (former, retired, then-, incoming, interim, acting); soft = strict, or one title's words wholly inside the other's, or a listed synonym (attorney/lawyer). Several titles ("; ") are aligned one-to-one. Blank vs blank is correct; blank vs a value is wrong.
   - *Source Descriptors:* strict (the same set of labels) and soft (per-label partial credit: identical, a whole word inside the other, near-identical spelling, or close in meaning). Reported where the GT has a descriptor, and how often the model adds one where it doesn't.
   - *Source Justification* (`sj_eval/`), by **token F1** (word overlap between the two extracted spans; pass >= 0.5): Source (the GT's SJ found anywhere among the source's rows), Placement (on the right row), Concat (parts of a multi-part SJ), and precision (the model's SJ parts that match the GT's). Each has a pass rate, a mean F1 and an exact-span rate. SJ parts are split on " | " only. "SJ copies" counts the same SJ part on 2+ rows of one named source (v62 says capture each SJ once).
   - *Parked found:* how many of the parked rows' sentences the model annotated, and how it typed them. Never scored.
2. **Breakouts** by every filled-in column of `story-tags.csv` (the same table per tag value; clusters under `--min-cluster-rows` GT rows are marked `*`).
3. **Legacy scores** (statement recall/precision, Type, Name, Title under the pre-v62 matching and rules), only to compare with earlier benchmarks. There is no legacy SJ score.

**Files written** (in `--out-dir`): `v62_eval_summary.csv` (per model), `v62_eval_per_story.csv`, `v62_eval_by_tag.csv`, `v62_eval_rows.csv` (every GT row with its paired model row and the verdict per field, plus model-only rows -- the place to look up any miss), `v62_eval_sj_detail.csv` (every SJ comparison with its F1 and reason), `v62_eval_untyped_by_gt_type.csv`, `v62_eval_legacy_summary.csv`.

**Self-test (identity):** score the GT against itself -- every v62 figure must be 100%. Write each GT CSV as `story{N}_identity_v62.csv` (header `Sourced Statement,Type of Source,Name of Source,Title of Source,Source Descriptors,Source Justification`, `null` for empty fields) into a folder and run `eval_v62.py --pred-glob "that/folder/story*_v62.csv" --no-legacy`. Passed on all 165 stories on 2026-12-02.

**Format-repaired view (`v62_repair.py`, 2026-12-04):** rows set aside as malformed (CSV quoting errors) count as missed in the main scores. `python3 v62_repair.py` builds a second set of CSVs, `llm_results/v62_benchmark/repaired/run{R}/`, by applying one deterministic quoting repair to every model's saved raw response (no API calls; rows the main parser kept are unchanged; ambiguous rows stay unrepaired and are listed in `repaired/repair_log.csv`, totals in `repaired/SUMMARY.txt`). Score it with `--pred-glob "llm_results/v62_benchmark/repaired/run1/story*_v62.csv"`; the variance runs are compared on this view. `python3 v62_repair.py --selftest` checks the repair on the error kinds found. The reasons for both choices are in `benchmarking/v62-methods-decisions.md`.

### Score reference

Every score in `v62_eval_summary.csv`, `v62_eval_per_story.csv` and `v62_eval_by_tag.csv`. "Printed" is the column label in the table `eval_v62.py` prints; the CSV has all columns, the printed table a selection.

**Units and pooling.** A *GT row* is one row of the GT CSV; a *model row* one row of the model's CSV. A GT row is *found* when it is paired with a model row (see Statements). The summary and the tag breakouts **pool** counts over every row of a model (sum of numerators / sum of denominators), so a story with many rows weighs more than a short one; `v62_eval_per_story.csv` has the same scores per story. Parked rows (`parked-not-defined-rows.csv`) and the model rows paired to them are left out of every score below except the Parked counts. Matching thresholds: same sentence = fuzzy ratio >= 90 after lowercasing and straightening quotes; same Name = fuzzy ratio > 80; SJ parts match at token F1 >= 0.5; SJ placement margin = 1 statement.

**Statements**

| Printed | CSV column | Meaning | Formula |
|---|---|---|---|
| Stmt recall | `Stmt_Recall` | Share of GT rows the model found | GT rows found / GT rows. Found = paired one-to-one with a model row that shares at least one whole sentence, or (when the model joined two GT statements into one row) sharing sentences with a model row already paired to a *different* statement. Identical-text GT rows (joint credit) each need their own model row. |
| Stmt prec | `Stmt_Precision` | Share of model rows that match a GT row | model rows paired / model rows. A model row that is part of a GT statement the model split in two counts as paired. |
| Cover rec | `Stmt_Coverage_Recall` | How much of each GT statement the paired model row covers | mean over one-to-one pairs of (GT row's sentences matched in the model row / GT row's sentences) |
| -- | `Stmt_Coverage_Precision` | How much of each model statement is in the GT row | mean over one-to-one pairs of (model row's sentences matched in the GT row / model row's sentences) |

**Type of Source** -- graded on found GT rows only (the GT row and its paired model row).

| Printed | CSV column | Meaning | Formula |
|---|---|---|---|
| Type | `Type` | Type correct | found rows where the model's type, mapped to the six v62 types (case/plural/underscore variants only), equals GT / found rows. Unresolved, blank and off-list types count as wrong. |
| -- | `Unresolved_Rows` | Model rows typed `Unresolved` | count, over all model rows |
| -- | `Missing_Type_Rows` | Model rows with a blank type | count, over all model rows |
| -- | `Unmapped_Type_Rows` | Model rows with any other type name | count, over all model rows (the names are in `v62_eval_rows.csv`) |
| Untyped | `Found_Untyped_Rows` | Statements the model found but did not type | found rows whose model type is Unresolved, blank or off-list; `v62_eval_untyped_by_gt_type.csv` breaks them down by the GT type |

**Name of Source** -- found rows.

| Printed | CSV column | Meaning | Formula |
|---|---|---|---|
| Name | `Name_When_Named` | Name correct where GT has one | found rows with a GT Name and model Name fuzzy ratio > 80 / found rows with a GT Name |
| -- | `Name_Added_When_Absent` | Name written where GT has none | found rows with no GT Name where the model wrote one / found rows with no GT Name |

**Title of Source** -- found rows. Titles are compared after lowercasing, dropping articles and the possessive "'s", and expanding standard abbreviations (CEO, Rep., Sen., Gov., ...); several titles (joined with "; ") are aligned one-to-one. *Strict* pair: the same words in any order (token-sort ratio >= 90) and the same status word if either has one (former, retired, then, incoming, interim, acting, outgoing, emeritus). *Soft* pair: strict, or one title's words all inside the other's with the same status, or a listed synonym (attorney/lawyer, spokesperson/spokesman/spokeswoman). Blank vs blank is correct; blank vs a value is wrong.

| Printed | CSV column | Meaning | Formula |
|---|---|---|---|
| Title | `Title_Strict` | Title correct (strict) | found rows where every GT title has a strict match and there are no extra model titles (or both blank) / found rows |
| Title soft | `Title_Soft` | Title partly correct | mean over found rows of 2 x soft-matched titles / (GT titles + model titles); 1.0 for blank vs blank |
| -- | `Title_Strict_When_Present`, `Title_Soft_When_Present` | The same, on found rows where GT has a Title | as above, denominator = found rows with a GT Title |
| -- | `Title_Added_When_Absent` | Title written where GT has none | found rows with no GT Title where the model wrote one / found rows with no GT Title |

**Source Descriptors** -- found rows. An SD cell is a set of labels (split on commas, lowercased; "null" = empty).

| Printed | CSV column | Meaning | Formula |
|---|---|---|---|
| -- | `SD_Strict` | Same label set | found rows where the GT and model sets are identical (both empty counts) / found rows |
| SD present | `SD_Strict_When_Present` | Same label set, where GT has a descriptor | found rows with a GT SD and identical sets / found rows with a GT SD |
| -- | `SD_Soft_Recall_When_Present` | Partial credit for GT labels | mean over found rows with a GT SD of (GT labels matched / GT labels). A label pair matches if identical, one is a whole word inside the other, fuzzy ratio >= 80, or MiniLM similarity >= 0.65; one-to-one. |
| -- | `SD_Soft_Precision` | Partial credit for model labels | mean over found rows where the model wrote an SD of (model labels matched / model labels) |
| SD added | `SD_Added_When_Absent` | SD written where GT has none | found rows with no GT SD where the model wrote one / found rows with no GT SD |

**Source Justification** (`sj_eval/`). An SJ cell is split into parts on " | ". Two parts match when their token F1 >= 0.5 (token F1 = word overlap: 2 x shared words / (words in A + words in B)); GT and model parts are paired one-to-one, best F1 first. *Named sources* = Named Person / Named Organization rows with a Name, grouped by type + Name; a source's model parts are the SJs on the model rows paired to that source's GT rows (plus unpaired model rows with the same Name). *Unnamed* = every other GT row, scored row by row against the model rows paired to it. Each score is reported three ways: `_Pass` (share of items at or above the threshold -- the printed figure), `_Score` (mean token F1, misses = 0) and `_Exact` (share with identical spans, F1 = 1.0), with `_N` = the number of items. Rows where neither GT nor model has an SJ are not items (they are not counted as correct).

| Printed | CSV columns | Meaning | Items (the denominator) and pass rule |
|---|---|---|---|
| SJ source | `SJ_Source_*` | The GT's SJ found anywhere for the source | each distinct GT SJ part of a named source; passes if it matches one of that source's model SJ parts, wherever it sits |
| SJ placed | `SJ_Placement_*` (and `SJ_Placement_Named_*`, `SJ_Placement_Unnamed_*`) | The GT's SJ found on the right row | named: as SJ source, but the model part must sit within 1 of the source's own statements of where the GT has it; unnamed: each GT SJ part of the row, matched against the parts on the model rows paired to that row |
| -- | `SJ_Concat_*` | Multi-part SJs: share of parts found | each GT SJ with 2+ parts; `_Score` = parts found / parts, `_Pass` = all parts found |
| SJ prec | `SJ_Source_Precision_*` | Model SJs that are right, named sources | each distinct model SJ part of a named source; passes if it matches one of that source's GT SJ parts |
| SJ prec unn | `SJ_Unnamed_Precision_*` | Model SJs that are right, unnamed sources | each model SJ part on the model rows paired to an unnamed GT row; passes if it matches that row's GT SJ parts |
| SJ copies | `SJ_Copies` | SJs repeated across a source's rows | over the model's named sources: for each SJ part written on k > 1 rows of one source, k - 1 copies are counted (v62 captures each SJ once; Anonymous Source disclosures are exempt and Anonymous Sources are not named, so they never count) |

**Parked rows**

| Printed | CSV column | Meaning |
|---|---|---|
| -- | `Parked_Rows` | Parked GT rows for the scored stories |
| Parked found | `Parked_Found` | Parked rows whose statement the model annotated (paired as if they were GT rows) |
| -- | `Parked_Typed` | How the model typed them, e.g. "Unresolved 1; Missing 1; Unnamed Group of People 1" |

**Breakouts** (`v62_eval_by_tag.csv`): the same columns per value of each tag in `story-tags.csv`, pooled over that cluster's rows, plus `gt_rows`, `stories` and `small_n` (fewer than `--min-cluster-rows` GT rows, default 150; marked `*` when printed).

**Legacy table** (`v62_eval_legacy_summary.csv`) -- for comparison with earlier benchmarks only; **mean of per-story rates**, not pooled. Statements are matched by the pre-v62 rule: split at sentence and comma boundaries, best fuzzy ratio > 70 between any two pieces, one model row may serve several GT rows (the v2 matching fixes are off).

| Printed | CSV column | Formula |
|---|---|---|
| Stmt recall | `Statement_Match_Rate` | GT rows matched / GT rows |
| Stmt prec | `LLMStatement_Match_Precison` | GT rows matched / result rows with a model statement |
| Type | `Type_Match_Rate` | type equal (legacy name map) / matched rows |
| Name | `Name_Match_Rate` | Name fuzzy ratio > 80 / matched rows (blank vs blank counts as a match) |
| Title | `Title_Match_Rate` | MiniLM similarity > 0.55 on comma/sentence pieces, or (when the Name matches) one title inside the other, or similarity > 0.55 to the GT SJ + Title / matched rows |

### The benchmark run

The run sequence, budgets, checks and hand-back (and a prompt for running it from Claude Code) are in **`BENCHMARK_RUN_v62.md`**. In short: `nohup ./run_benchmark.sh small ... &`, then `flagship` -- two tiers of five models; for each, stage 1 (`--all --max-chars 15000`), stage 2 (`--all --min-chars 15001`), then variance runs 2 and 3 on the 32 stories in `benchmarking/GT data/variance-subset.csv`. Official scoring happens after the GT for the 12 double-coded stories is adjudicated (punchlist item 80, step D).

---

## Ground truth data

- **Benchmark GT:** `benchmarking/GT data/GT-2026/` (stories 1-43) and `benchmarking/GT data/GT-II/` (the rest), one CSV per story with the columns `No, Sourced Statements, Type of Source, Name of Source, Title of Source, Source Descriptors, Source Justification`. Every row uses one of the six v62 types. Source Justification parts are joined with " | ".
- **Migration log:** every GT change is recorded in `gt-ii-student-housekeeping.md` (by annotator) and `development-of-v59.md`; removed SJ copies are restorable from `benchmarking/GT data/sj-capture-once-removals.csv`.
- **Excluded stories** (not news stories, op-eds, influencer videos, a different experiment): `extracted_articles_boilerplate/excluded_from_benchmark/exclusion-list.csv`.
- **Older GT folders** (`benchmarking/GT data/` base files and `rev2025/`) are the pre-v59 ground truth used by the legacy pipeline.

## Inter-coder reliability

```bash
python inter_coder_reliability/v13all-icrclaude.py <annotator1.csv> <annotator2.csv>
```

Annotator CSV pairs are in `inter_coder_reliability/` (combined sets in `ICRcombined/`); the 2026 double-coded GT pairs are in `inter_coder_reliability/2026/` (AV's copies; SZ's are in GT-II -- see that folder's README). See `inter_coder_reliability/readme.md` for the methodology (per-column agreement, worked examples, Gwet's AC1 for Type of Source) and `inter_coder_reliability/CLAUDE.md` for the code. The ICR method for the 2026 pairs is being redesigned.

---

## Legacy pipelines (v40-v55, v59-v61)

Kept so earlier results can be reproduced. Not used for the v62 benchmark.

### Evolution

| Period | Prompts | Extraction | Scoring |
|---|---|---|---|
| 2024-2025 | v40-v55 (5 fields; v50+ flat JSON "Sourcing Table") | `v10-extract-multiple-LLMs.py` (and earlier `v*-extract*` scripts) | `eval_multi_llm_article.py` |
| Sep 2025-Nov 2026 | v59 schema (6th field, Source Descriptors), v60, v60sj, v61 (CSV output) | `run_v59_gt_benchmark.py` (never committed), then `run_v61.py` | `eval_multi_llm_article_v2.py` (+ `sj_eval/` with MiniLM similarity) |
| Dec 2026 | v62 | `run_v62.py` (= `run_v61.py` + body-only input, truncation/row checks, run log fields, size filters) | `eval_v62.py` + `v62_scoring.py` (sentence-overlap pairing, lexical Title, token-F1 SJ, type buckets, tags) |

### v10 extraction: `v10-extract-multiple-LLMs.py`

Reads `.txt` articles from `2025_input_stories/` (a staging folder: copy stories in from `extracted_articles_boilerplate/` first), sends them to the models below with prompts `new_prompts/system_prompt_v{N}.txt` / `user_prompt_v{N}.txt`, and expects JSON. It cannot run v61/v62 (CSV output, 6 fields). API key: `openrouter_key.txt` or `OPENROUTER_API_KEY`.

```
usage: v10-extract-multiple-LLMs.py [-h] [-m MODELS] [-s STRING] [-t TIMES] [-pv PROMPT_VERSION]
  -m, --models          'all', a provider name, or comma-separated model names
  -s, --string          Custom prefix for the output directory name
  -t, --times           Number of times to repeat the experiment loop (default: 1)
  -pv, --prompt-version Prompt version to use (e.g., v55)
```

```bash
python v10-extract-multiple-LLMs.py -m all -pv v55 -t 3
```

Output: `llm_results/{prefix}_llm_results_{timestamp}/{model}/{article}/` with a `.json` (raw response) and a `.csv` (`SourcedStatement`, `SourceType`, `Name`, `Title`, `Justification`). Pre-v50 prompts use a nested JSON structure grouped by source type.

Models in v10: anthropic (claude-3.5-sonnet, claude-3.7-sonnet, claude-3.7-sonnet:thinking, claude-sonnet-4), google (gemini-2.5-pro, gemini-pro-1.5), openai (gpt-4.1-mini, chatgpt-4o-latest, gpt-4.1), meta (llama-4-maverick, llama-3.1-405b-instruct), nvidia (llama-3.1-nemotron-70b-instruct), deepseek (deepseek-r1-0528, deepseek-chat-v3-0324).

### Legacy evaluation: `eval_multi_llm_article.py`

Edit `main()` to set `human_gt_dir`, `llm_base_dirs`, `model_names`, `valid_article_ids` and `output_dir`, then run `python eval_multi_llm_article.py`. Matching is set in `configure.py` (`fuzz_split`, threshold 70); Title and Justification use MiniLM semantic similarity at 0.55. Output per model: `{model}_all_metrics.csv`, `{model}_avg_metrics.csv`, plots.
