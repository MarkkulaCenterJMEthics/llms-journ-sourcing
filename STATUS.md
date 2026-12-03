# Benchmark run status

Updated 2026-12-03 20:21 UTC -- 776 calls logged, total spend $7.26.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 151/165 | NO_ROWS 13 (0) | $1.07 | 2026-12-03 20:14 |
| gemini-3-8-flash | 148/165 | FAILED 4, NO_ROWS 1 (3) | $2.22 | 2026-12-03 20:14 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 20:14 |
| haiku-5-5 | 151/165 | FAILED 1 (0) | $1.01 | 2026-12-03 20:14 |
| qwen3-8-flash | 151/165 | NO_ROWS 3 (0) | $2.42 | 2026-12-03 20:14 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
