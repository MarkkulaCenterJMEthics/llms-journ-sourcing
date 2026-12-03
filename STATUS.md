# Benchmark run status

Updated 2026-12-03 21:11 UTC -- 825 calls logged, total spend $8.39.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 157/165 | NO_ROWS 13 (0) | $1.14 | 2026-12-03 21:08 |
| gemini-3-8-flash | 165/165 | FAILED 5, NO_ROWS 1 (0) | $2.96 | 2026-12-03 21:05 |
| gpt-6-luna | 165/165 | - (0) | $0.63 | 2026-12-03 21:07 |
| haiku-5-5 | 160/165 | FAILED 1 (0) | $1.20 | 2026-12-03 21:08 |
| qwen3-8-flash | 153/165 | NO_ROWS 3 (0) | $2.46 | 2026-12-03 21:03 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
