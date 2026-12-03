# Benchmark run status

Updated 2026-12-03 21:42 UTC -- 848 calls logged, total spend $8.92.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | NO_ROWS 13 (0) | $1.24 | 2026-12-03 21:15 |
| gemini-3-8-flash | 165/165 | FAILED 5, NO_ROWS 1 (0) | $2.96 | 2026-12-03 21:05 |
| gpt-6-luna | 165/165 | - (0) | $0.63 | 2026-12-03 21:07 |
| haiku-5-5 | 165/165 | FAILED 1 (0) | $1.32 | 2026-12-03 21:13 |
| qwen3-8-flash | 163/165 | NO_ROWS 3 (0) | $2.78 | 2026-12-03 21:31 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
