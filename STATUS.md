# Benchmark run status

Updated 2026-12-03 21:52 UTC -- 938 calls logged, total spend $9.94.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 2/32 | 0/32 | NO_ROWS 13 (0) | $1.25 | 2026-12-03 21:45 |
| gemini-3-8-flash | 165/165 | 27/32 | 0/32 | FAILED 5, NO_ROWS 1 (0) | $3.55 | 2026-12-03 21:51 |
| gpt-6-luna | 165/165 | 32/32 | 3/32 | - (0) | $0.76 | 2026-12-03 21:51 |
| haiku-5-5 | 165/165 | 20/32 | 0/32 | FAILED 1 (0) | $1.49 | 2026-12-03 21:50 |
| qwen3-8-flash | 165/165 | 4/32 | 0/32 | NO_ROWS 3 (0) | $2.89 | 2026-12-03 21:48 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
