# v62 benchmark: methods decisions log

Source for the paper's methods section. One entry per decision, dated, with what was decided and why.
Append an entry each time a decision is confirmed; never rewrite an old one (add a later entry that supersedes it).
Detail on the runner and evaluator is in README.md and BENCHMARK_RUN_v62.md; this file records *choices*.

## Run design

**2026-12-02 -- Models and tiers.** One model per provider in each tier. Small tier (Run 1): Claude Haiku 5.5,
GPT-6 Luna, Gemini 3.8 Flash, Qwen3.8 Flash, DeepSeek V4.1 Flash. Flagship tier (Run 2): Claude Sonnet 5.5,
GPT-6.1 Sol, Gemini 4 Hydrogen, Qwen4 Max, DeepSeek V4 Pro. All via OpenRouter, temperature 0, zero-shot,
prompts v62 (system + user, CSV output, 6 fields). Open-weights models pinned to one host at a stated precision,
no fallback (a host switch changes the model's numerics and breaks the prompt cache).

**2026-12-03 -- Run 3 models.** Mistral Large 4 (host: Mistral) and Nemotron 3 Ultra (host: CoreWeave, bf16)
only, out of four tested candidates. Run 3 started 2026-12-04 10:30 with the same stages and budgets as the
flagship tier.

**2026-12-02 -- Stages.** Stage 1: the 151 stories up to 15,000 characters (shortest first). Stage 2: the 14
longer stories. Stage 3: variance runs -- runs 2 and 3 of a fixed 32-story subset
(`benchmarking/GT data/variance-subset.csv`), so those stories have three runs per model. Each stage is passed
up to 3 times, 5 minutes apart; a pass retries only calls that FAILED (error), returned NO_ROWS (no table) or
were TRUNCATED (hit the output limit).

**2026-12-03 -- Provider cut-offs count as failures.** A response that ends with `finish_reason=error` (the
provider stopped mid-stream) is retried like any failed call, not saved as a result. Four such Qwen3.8 Flash
outputs saved before the fix were set aside (`llm_results/v62_benchmark/superseded/qwen_finish_error/`) and
re-run.

**2026-12-03 -- Wall-clock cap per call.** 30 minutes per attempt (45 minutes for DeepSeek V4 Pro, whose
longest stories take 17-22 minutes); a second cap timeout ends the call as FAILED. Needed because OpenRouter's
keep-alive bytes stop a read timeout from ever firing. No call hit the cap in Runs 1-2.

## Scoring: missing and malformed output

**2026-12-04 -- A story with no CSV counts as missed** (against recall), whatever the cause. The report gives
each missing story's cause -- **policy** (a provider's content filter) or **technical failure** -- and names the
provider in the footnote. Technical failures are retried / re-run until none remain before scoring, so in the
final tables a missing story should only ever be a policy block.
- Finding (2026-12-03/04): Alibaba's output content filter (HTTP 403 `content_policy_violation` /
  `data_inspection_failed`, "Output data may contain inappropriate content") blocks Qwen on China-political
  stories. Qwen4 Max (Alibaba): stories 95, 160, 206 in run 1 and 160 in runs 2 and 3, each 5 of 5 attempts.
  Qwen3.8 Flash's earlier cut-offs on 160 and 206 stopped exactly at Taiwan / Xi Jinping rows (same filter
  ending the stream). All other models answered these stories.

**2026-12-04 -- Malformed rows: main score counts them as missed; a repaired view is reported alongside.**
- What they are: every row the parser sets aside (`_row_issues.csv`, "N fields, not 6") is a CSV *quoting*
  error on a field containing commas or quotation marks -- which sourced statements nearly always do. Four kinds:
  (A) no opening field quote, the row starts with the story's curly quote; (B) the outer field quote missing,
  the row starts with an escaped `""`; (C) an inner quote not doubled / one quote too many; (D) an unquoted
  later field containing a comma (e.g. a Title "founder of 1,000 Mothers..."). Rates differ widely by model;
  Gemini 4 Hydrogen and GPT-6.1 Sol had none in 229 calls each.
- The runner never retries a call because of malformed rows (only whole-call failures are retried), for every
  model alike: per-row retries would give badly formatting models extra draws (best-of-n).
- **Main tables:** malformed rows count as missed; each model's malformation rate is reported beside its scores.
- **Repaired view** (`v62_repair.py`, output `llm_results/v62_benchmark/repaired/`): one deterministic repair
  applied identically to every model's saved raw response, no API calls. It anchors on the Type of Source value,
  takes the text left of it as the statement and requires exactly four fields to its right, then strips the
  broken field quotes. A record swallowing the next row(s) is split back line by line. Ambiguous cases (an
  unquoted comma inside Name/Title/SD/SJ) are left unrepaired and listed. Every row the main parser kept is kept
  unchanged (checked on every file). Used to separate formatting loss from annotation quality.
- **Variance across runs 1-3 is computed on the repaired view**, so all three runs are complete tables.
  Malformation is mostly sporadic at temperature 0 (a story malformed in 1 of 3 runs is common; in all 3, rare),
  so unrepaired tables would mix formatting noise into the run-to-run variance.
- Responses without a CSV header line: read by the parser (the first data row is kept, verified); reported,
  not penalised.

**Pending (2026-12-04, budget-gated, not decided):** after the evaluation, possibly re-run selected models with a
JSON-output prompt (converted to CSV after the run, then scored the same way; this was the 2024-25 method), to
test whether the output format itself affects malformation and scores. Decide per model on cost.

## Inter-coder reliability (13 adjudicated dual-coded stories, ~6% of GT rows)

**2026-12-03 -- Adjudication classes:** technical miss / interpretive / rule gap / shared error; every
decision in `inter_coder_reliability/2026/adjudication-log.csv`.
**2026-12-03 -- The planned 100-row adjudication of the older ICR set was dropped**; instead each annotator codes 5
of the other's stories (10 new dual-coded stories, later in December), adjudicated the same way.
**2026-12-03 -- ICR versions:** V1 = as coded (interpretive + technical differences); V2 = interpretive only
(technical misses and shared errors corrected from the log). A statement one coder caught and the other missed
counts as a disagreement (on Sourced Statements only; the other fields are gated). Measures: Krippendorff's alpha
per field (same distance functions as v13 for continuity; Source Descriptors = 1 - Jaccard), Gwet's AC1 for Type,
a plain-agreement table using the benchmark's matching rules, and gamma (Mathet et al. 2015) for the statement
layer (feasibility passed; to be added).
**2026-12-03 -- "Reasonable alternative" marking:** interpretive items get `interp_kind` = alternative (both values
could stand) or exclusive (only one can be right), after DeRegnaucourt et al., JMIR Formative Research
2026;10:e85572 -- enables a V3 score in which alternatives count as agreement.
