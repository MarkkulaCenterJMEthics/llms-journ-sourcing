# Benchmark run status

Updated 2026-12-03 18:10 UTC -- 686 calls logged, total spend $5.92.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 125/165 | NO_ROWS 10 (10) | $0.93 | 2026-12-03 18:08 |
| gemini-3-8-flash | 146/165 | FAILED 4, NO_ROWS 1 (5) | $2.11 | 2026-12-03 16:50 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 16:08 |
| haiku-5-5 | 150/165 | FAILED 1 (1) | $1.00 | 2026-12-03 16:18 |
| qwen3-8-flash | 97/165 | NO_ROWS 1 (1) | $1.36 | 2026-12-03 18:04 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
