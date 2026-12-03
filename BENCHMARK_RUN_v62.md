# v62 benchmark run -- handoff

Read `README.md` first ("The v62 pipeline"): it explains the files, every option, the outputs, the log and how redos work. This page is the run sequence. Two ways to run it: (a) the commands yourself, or (b) let Claude Code run and track it.

**Do not change prompts, GT or scoring code during the run.** If something looks wrong, stop and report it.

## What gets run

- **Run 1 -- small/fast tier** (`--tier small`): Claude Haiku 5.5, GPT-6 Luna, Gemini 3.8 Flash, Qwen3.8 Flash, DeepSeek V4.1 Flash. Estimated ~$16-25 for all 165 stories + ~$8 for the variance runs.
- **Run 2 -- flagship tier** (`--tier flagship`): Claude Sonnet 5.5, GPT-6.1 Sol, Gemini 4 Hydrogen, Qwen4 Max, DeepSeek V4 Pro. Estimated ~$90-140 + ~$40-55 for the variance runs.
- Each tier: **stage 1** = the 151 shorter stories, **stage 2** = the 14 long ones (body > 15,000 characters), then **variance runs** 2 and 3 on the 32 stories in `benchmarking/GT data/variance-subset.csv` (~20% of GT rows), to measure run-to-run variation.
- All calls: v62 prompts, zero-shot, reasoning effort medium, seed 62, each model's own output cap (128k; Gemini 3.8 Flash 65,536). DeepSeek is pinned to DeepInfra (fp8) and Qwen to Alibaba, so every call runs on the same host and precision.
- Rough timing: the slowest models (Qwen3.8 Flash, DeepSeek V4 Pro) take ~4 minutes per story; with 3 parallel calls per model a full tier takes several hours. Run 1 and run 2 can go one after the other.

## Setup (once)

```bash
cd llms-journ-sourcing
git pull                      # branch v59
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab')"
# API key: a line OPENROUTER_API_KEY=sk-or-... in .env at the repo root (git-ignored; never commit it)
python run_v62.py --tier small --stories 5 9 --dry-run      # must list the v62 prompts and 2 stories, no errors
```

## (a) Commands, in order

The `--budget` values are hard caps per command (all models in that command together); the estimates above are well inside them. The variance story list is read from the saved file:

```bash
VAR=$(tail -n +2 "benchmarking/GT data/variance-subset.csv" | tr '\n' ' ')
```

**Live status** -- start this first, in a second terminal (or in the background), and leave it running for the whole run. Every 10 minutes it pushes a one-file `STATUS.md` (stories done per model and run, failures, spend) to the branch `run-status`; it never touches your working files or the `v59` branch:

```bash
python run_status.py --watch 10 --push
```

Anyone can check it with `git fetch -q origin run-status && git show origin/run-status:STATUS.md` (or open the `run-status` branch on GitHub). `python run_status.py` alone prints the status once.

**Run 1 -- small tier**

```bash
python run_v62.py --tier small --all --max-chars 15000 --order shortest --budget 30     # 1a: stage 1
python run_v62.py --tier small --all --min-chars 15001 --budget 15                      # 1b: stage 2
python run_v62.py --tier small --stories $VAR --runs 2 3 --budget 20                    # 1c: variance
```

**Run 2 -- flagship tier**

```bash
python run_v62.py --tier flagship --all --max-chars 15000 --order shortest --budget 130  # 2a: stage 1
python run_v62.py --tier flagship --all --min-chars 15001 --budget 60                    # 2b: stage 2
python run_v62.py --tier flagship --stories $VAR --runs 2 3 --budget 80                  # 2c: variance
```

**After each command:**

1. Open `llm_results/v62_benchmark/usage_log.csv`. Every story x model should have a line with status `ok`.
2. `FAILED`, `NO_ROWS` or `TRUNCATED`: run the **same command again** -- finished stories are skipped, these are retried. (For TRUNCATED on a model below its own maximum, add a higher `--max-tokens`.) If the same story fails 3 times in a row, note it and move on.
3. Look at any `*_row_issues.csv` files (rows the model wrote with the wrong number of fields, or an off-list Type of Source). Don't fix them; just note how many.
4. A budget stop ("skipped: budget cap reached") means re-run with a higher `--budget` -- report the spend so far first.

**Optional check after run 1** (not the official scores -- the GT for 12 stories is still being adjudicated):

```bash
python eval_v62.py --pred-glob "llm_results/v62_benchmark/run1/story*_v62.csv" --out-dir benchmarking/metrics/v62_prelim
```

**Hand back:** the whole `llm_results/v62_benchmark/` folder (run1/, run2/, run3/, usage_log.csv), plus a short note: total spend per tier, any story that kept failing, row-issue counts, anything odd.

## (b) Run it from Claude Code

After `git pull` and the setup above, start Claude Code in the repo and give it this prompt:

> Read README.md ("The v62 pipeline") and BENCHMARK_RUN_v62.md in this repo. First start the live status watcher in the background (`python run_status.py --watch 10 --push`) and leave it running until the whole run is finished. Then run the v62 benchmark exactly as BENCHMARK_RUN_v62.md section (a) lays out: run 1 (commands 1a, 1b, 1c), then run 2 (2a, 2b, 2c), one command at a time, each in the background so you're notified when it finishes. Don't modify any code, prompts, GT files or the story texts. After each command, read llm_results/v62_benchmark/usage_log.csv and tell me: calls by status, spend so far, and any row_issues files; re-run the same command for FAILED/NO_ROWS/TRUNCATED as the doc says (at most 3 times per story), and stop and ask me before raising any --budget or if anything doesn't match the doc. When everything is done, give me the hand-back summary from the doc: spend per tier, stories that kept failing, row-issue counts per model, and anything unusual you saw in the log.
