# Benchmark run status

Updated 2026-12-04 02:17 UTC -- 1454 calls logged, total spend $22.98.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 13 (0) | $1.73 | 2026-12-03 22:59 |
| deepseek-v4-pro | 6/165 | 0/32 | 0/32 | - (0) | $0.40 | 2026-12-04 02:11 |
| gemini-3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 5, NO_ROWS 1 (0) | $4.97 | 2026-12-03 22:03 |
| gemini-4-hydrogen | 39/165 | 0/32 | 0/32 | - (0) | $2.86 | 2026-12-04 02:15 |
| gpt-6-1-sol | 61/165 | 0/32 | 0/32 | - (0) | $1.98 | 2026-12-04 02:16 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 32/32 | FAILED 1 (0) | $1.83 | 2026-12-03 22:04 |
| qwen3-8-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 3 (0) | $4.00 | 2026-12-03 23:40 |
| qwen4-max | 26/165 | 0/32 | 0/32 | FAILED 1 (1) | $0.84 | 2026-12-04 02:14 |
| sonnet-5-5 | 151/165 | 0/32 | 0/32 | - (0) | $3.52 | 2026-12-04 02:13 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
