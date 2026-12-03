# Benchmark run status

Updated 2026-12-03 16:00 UTC -- 272 calls logged, total spend $1.61.

| model | run 1 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|
| deepseek-v4-1-flash | 15/165 | NO_ROWS 1 (1) | $0.08 | 2026-12-03 15:59 |
| gemini-3-8-flash | 29/165 | FAILED 1 (1) | $0.46 | 2026-12-03 15:58 |
| gpt-6-luna | 113/165 | - (0) | $0.37 | 2026-12-03 15:59 |
| haiku-5-5 | 98/165 | - (0) | $0.52 | 2026-12-03 15:59 |
| qwen3-8-flash | 15/165 | - (0) | $0.18 | 2026-12-03 15:54 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
