# Benchmark run status

Updated 2026-12-03 16:10 UTC -- 385 calls logged, total spend $2.30.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 30/165 | NO_ROWS 2 (2) | $0.17 | 2026-12-03 16:04 |
| gemini-3-8-flash | 53/165 | FAILED 1 (1) | $0.59 | 2026-12-03 16:09 |
| gpt-6-luna | 151/165 | - (0) | $0.53 | 2026-12-03 16:08 |
| haiku-5-5 | 125/165 | FAILED 1 (1) | $0.74 | 2026-12-03 16:08 |
| qwen3-8-flash | 22/165 | - (0) | $0.26 | 2026-12-03 16:05 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
