# Benchmark run status

Updated 2026-12-03 22:02 UTC -- 1038 calls logged, total spend $11.47.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 4/32 | 0/32 | NO_ROWS 13 (0) | $1.26 | 2026-12-03 21:47 |
| gemini-3-8-flash | 165/165 | 32/32 | 24/32 | FAILED 5, NO_ROWS 1 (0) | $4.61 | 2026-12-03 22:00 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 22/32 | FAILED 1 (0) | $1.75 | 2026-12-03 22:01 |
| qwen3-8-flash | 165/165 | 10/32 | 0/32 | NO_ROWS 3 (0) | $2.99 | 2026-12-03 21:57 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
