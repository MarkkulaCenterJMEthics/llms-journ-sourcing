# Benchmark run status

Updated 2026-12-03 18:51 UTC -- 723 calls logged, total spend $6.46.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 138/165 | NO_ROWS 13 (13) | $1.07 | 2026-12-03 18:21 |
| gemini-3-8-flash | 146/165 | FAILED 4, NO_ROWS 1 (5) | $2.11 | 2026-12-03 16:50 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 16:08 |
| haiku-5-5 | 150/165 | FAILED 1 (1) | $1.00 | 2026-12-03 16:18 |
| qwen3-8-flash | 118/165 | NO_ROWS 1 (1) | $1.76 | 2026-12-03 18:45 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
