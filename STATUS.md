# Benchmark run status

Updated 2026-12-03 17:00 UTC -- 589 calls logged, total spend $4.86.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 72/165 | NO_ROWS 6 (6) | $0.46 | 2026-12-03 16:42 |
| gemini-3-8-flash | 146/165 | FAILED 3, NO_ROWS 1 (4) | $2.11 | 2026-12-03 16:50 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 16:08 |
| haiku-5-5 | 150/165 | FAILED 1 (1) | $1.00 | 2026-12-03 16:18 |
| qwen3-8-flash | 58/165 | NO_ROWS 1 (1) | $0.76 | 2026-12-03 16:55 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
