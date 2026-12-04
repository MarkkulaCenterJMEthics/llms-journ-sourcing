# Benchmark run status

Updated 2026-12-04 07:38 UTC -- 2131 calls logged, total spend $70.35.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 13 (0) | $1.73 | 2026-12-03 22:59 |
| deepseek-v4-pro | 165/165 | 3/32 | 0/32 | - (0) | $14.20 | 2026-12-04 07:30 |
| gemini-3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 5, NO_ROWS 1 (0) | $4.97 | 2026-12-03 22:03 |
| gemini-4-hydrogen | 165/165 | 19/32 | 0/32 | - (0) | $17.98 | 2026-12-04 07:37 |
| gpt-6-1-sol | 165/165 | 30/32 | 0/32 | - (0) | $8.35 | 2026-12-04 07:37 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 32/32 | FAILED 1 (0) | $1.83 | 2026-12-03 22:04 |
| qwen3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 1, NO_ROWS 3 (0) | $4.00 | 2026-12-04 01:39 |
| qwen4-max | 162/165 | 11/32 | 0/32 | FAILED 11 (9) | $9.75 | 2026-12-04 07:36 |
| sonnet-5-5 | 165/165 | 32/32 | 32/32 | - (0) | $6.67 | 2026-12-04 07:34 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
