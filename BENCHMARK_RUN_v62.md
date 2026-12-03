# v62 benchmark run -- handoff

Read `README.md` first ("The v62 pipeline"): it explains the files, every option, the outputs, the log and how redos work. This page is the run sequence. Two ways to start it: (a) one command per tier yourself, or (b) let Claude Code start and watch it. Either way the run itself is `run_benchmark.sh`, started detached so it keeps going if the terminal or Claude Code closes.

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
# API key: a line OPENROUTER_API_KEY=sk-or-... in .env at the repo root (git-ignored; ## (a) One command per tier

`run_benchmark.sh <tier>` runs a whole tier: stage 1 (151 shorter stories), stage 2 (14 long stories), then the variance runs 2 and 3 (32 stories). It:

- keeps the Mac awake while it runs (`caffeinate`) -- **keep the laptop plugged in with the lid open**;
- starts the live status watcher: every 10 minutes `STATUS.md` (stories done per model and run, failures, spend) is pushed to the branch **`run-status`** -- it never touches your working files or the `v59` branch;
- runs each stage up to 3 times, 5 minutes apart, until every story x model CSV exists (finished stories are skipped; FAILED / NO_ROWS / TRUNCATED ones are retried -- this also rides out short internet outages);
- logs everything to `llm_results/v62_benchmark/run_<tier>.log`.

Start it with `nohup ... &` so it keeps running when the terminal or Claude Code closes:

```bash
mkdir -p llm_results/v62_benchmark
nohup ./run_benchmark.sh small > llm_results/v62_benchmark/run_small.log 2>&1 &         # run 1
# when run_small.log ends with "tier small: finished":
nohup ./run_benchmark.sh flagship > llm_results/v62_benchmark/run_flagship.log 2>&1 &   # run 2
```

**Checking on it:** `tail llm_results/v62_benchmark/run_small.log` on the machine; from anywhere, `git fetch -q origin run-status && git show origin/run-status:STATUS.md` (or open the `run-status` branch on GitHub).

**After a reboot, crash or long outage:** run the same `nohup ./run_benchmark.sh <tier> ...` line again. It continues where it stopped (finished stories are skipped).

**When a tier finishes** (the log ends with `tier <tier>: finished`; if a stage reports "still missing" after 3 passes, re-run the same line once more):

1. `usage_log.csv`: every story x model should have an `ok` line. A story that keeps failing: note it.
2. Look at any `*_row_issues.csv` files (rows with the wrong number of fields, or an off-list Type of Source). Don't fix them; note how many.
3. A budget stop ("skipped: budget cap reached") in the log: report the spend before going further. Budget caps per pass are set in `run_benchmark.sh` (small: 30 / 15 / 20 USD for the three stages; flagship: 130 / 60 / 80) -- well above the estimates; a retry pass can spend up to its cap again, so watch the spend in `STATUS.md`.

**Then re-read the saved responses with the current parser** (no API calls -- recovers rows an older parser version misread; see reparse_log.csv):

```bash
python run_v62.py --all --reparse
```

**Optional check after run 1** (not the official scores -- the GT for 12 stories is still being adjudicated):

```bash
python eval_v62.py --pred-glob "llm_results/v62_benchmark/run1/story*_v62.csv" --out-dir benchmarking/metrics/v62_prelim
```

**Hand back:** the whole `llm_results/v62_benchmark/` folder (run1/, run2/, run3/, usage_log.csv, the run logs), plus a short note: total spend per tier, any story that kept failing, row-issue counts, anything odd.

**Running a single stage by hand** (only if needed): the commands the script runs are `python run_v62.py --tier <tier> --all --max-chars 15000 --order shortest --budget <cap>`, then `--all --min-chars 15001`, then `--stories <the variance list> --runs 2 3`.

## (b) Start it from Claude Code

After `git pull` and the setup above, start Claude Code in the repo and give it this prompt:

> Read README.md ("The v62 pipeline") and BENCHMARK_RUN_v62.md in this repo. Start run 1 exactly as BENCHMARK_RUN_v62.md section (a) shows: `mkdir -p llm_results/v62_benchmark` and then `nohup ./run_benchmark.sh small > llm_results/v62_benchmark/run_small.log 2>&1 &` -- detached with nohup, so it keeps running if this session closes; don't run the stages yourself and don't wrap it in your own background task. Don't modify any code, prompts, GT files or the story texts. Check progress by reading run_small.log and llm_results/v62_benchmark/usage_log.csv when I ask, and tell me: stories done per model, calls by status, spend so far, and any row_issues files. When run_small.log ends with "tier small: finished", give me that summary, then start run 2 the same way with `nohup ./run_benchmark.sh flagship > llm_results/v62_benchmark/run_flagship.log 2>&1 &`. If a stage reports "still missing" after its 3 passes, re-run the same nohup line once; if stories still fail after that, or the log shows a budget stop, or anything doesn't match the doc, stop and ask me. When both tiers are done, give me the hand-back summary from the doc: spend per tier, stories that kept failing, row-issue counts per model, and anything unusual in the logs.
