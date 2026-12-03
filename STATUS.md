# Benchmark run status

Updated 2026-12-03 16:30 UTC -- 516 calls logged, total spend $3.51.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 55/165 | NO_ROWS 5 (5) | $0.35 | 2026-12-03 16:28 |
| gemini-3-8-flash | 113/165 | FAILED 2, NO_ROWS 1 (3) | $1.17 | 2026-12-03 16:22 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 16:08 |
| haiku-5-5 | 150/165 | FAILED 1 (1) | $1.00 | 2026-12-03 16:18 |
| qwen3-8-flash | 38/165 | - (0) | $0.46 | 2026-12-03 16:25 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
