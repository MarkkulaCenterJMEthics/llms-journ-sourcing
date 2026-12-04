# Benchmark run status

Updated 2026-12-04 07:18 UTC -- 2002 calls logged, total spend $64.17.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 13 (0) | $1.73 | 2026-12-03 22:59 |
| deepseek-v4-pro | 165/165 | 0/32 | 0/32 | - (0) | $13.92 | 2026-12-04 07:04 |
| gemini-3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 5, NO_ROWS 1 (0) | $4.97 | 2026-12-03 22:03 |
| gemini-4-hydrogen | 165/165 | 0/32 | 0/32 | - (0) | $16.02 | 2026-12-04 06:50 |
| gpt-6-1-sol | 165/165 | 0/32 | 0/32 | - (0) | $6.98 | 2026-12-04 06:47 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 32/32 | FAILED 1 (0) | $1.83 | 2026-12-03 22:04 |
| qwen3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 1, NO_ROWS 3 (0) | $4.00 | 2026-12-04 01:39 |
| qwen4-max | 161/165 | 0/32 | 0/32 | FAILED 10 (10) | $9.09 | 2026-12-04 06:57 |
| sonnet-5-5 | 165/165 | 0/32 | 0/32 | - (0) | $4.76 | 2026-12-04 06:43 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
