# Benchmark run status

Updated 2026-12-04 03:07 UTC -- 1779 calls logged, total spend $43.41.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 13 (0) | $1.73 | 2026-12-03 22:59 |
| deepseek-v4-pro | 35/165 | 0/32 | 0/32 | - (0) | $2.42 | 2026-12-04 03:01 |
| gemini-3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 5, NO_ROWS 1 (0) | $4.97 | 2026-12-03 22:03 |
| gemini-4-hydrogen | 151/165 | 0/32 | 0/32 | - (0) | $13.30 | 2026-12-04 02:54 |
| gpt-6-1-sol | 151/165 | 0/32 | 0/32 | - (0) | $5.75 | 2026-12-04 02:38 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 32/32 | FAILED 1 (0) | $1.83 | 2026-12-03 22:04 |
| qwen3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 1, NO_ROWS 3 (0) | $4.00 | 2026-12-04 01:39 |
| qwen4-max | 118/165 | 0/32 | 0/32 | FAILED 2 (2) | $5.04 | 2026-12-04 03:05 |
| sonnet-5-5 | 151/165 | 0/32 | 0/32 | - (0) | $3.52 | 2026-12-04 02:13 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
