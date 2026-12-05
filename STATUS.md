# Benchmark run status

Updated 2026-12-05 20:32 UTC -- 3020 calls logged, total spend $133.53.

| model | run 1 done | run 2 done | run 3 done | not ok (open) | spend | last call (UTC) |
|---|---|---|---|---|---|---|
| deepseek-v4-1-flash | 165/165 | 32/32 | 32/32 | NO_ROWS 13 (0) | $1.73 | 2026-12-03 22:59 |
| deepseek-v4-pro | 165/165 | 32/32 | 32/32 | - (0) | $19.37 | 2026-12-04 09:33 |
| gemini-3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 5, NO_ROWS 1 (0) | $4.97 | 2026-12-03 22:03 |
| gemini-4-hydrogen | 165/165 | 32/32 | 32/32 | - (0) | $22.28 | 2026-12-04 07:53 |
| gpt-6-1-sol | 165/165 | 32/32 | 32/32 | - (0) | $9.30 | 2026-12-04 07:45 |
| gpt-6-luna | 165/165 | 32/32 | 32/32 | - (0) | $0.86 | 2026-12-03 21:57 |
| haiku-5-5 | 165/165 | 32/32 | 32/32 | FAILED 1 (0) | $1.83 | 2026-12-03 22:04 |
| mistral-large-4 | 165/165 | 32/32 | 32/32 | - (0) | $11.95 | 2026-12-04 22:32 |
| nemotron-3-ultra | 165/165 | 32/32 | 32/32 | NO_ROWS 2 (0) | $9.87 | 2026-12-04 21:51 |
| opus-5-5 | 165/165 | 32/32 | 32/32 | - (0) | $28.06 | 2026-12-05 20:31 |
| qwen3-8-flash | 165/165 | 32/32 | 32/32 | FAILED 4, NO_ROWS 3 (0) | $4.00 | 2026-12-04 22:36 |
| qwen4-max | 162/165 | 31/32 | 31/32 | FAILED 17 (15) | $12.65 | 2026-12-04 09:50 |
| sonnet-5-5 | 165/165 | 32/32 | 32/32 | - (0) | $6.67 | 2026-12-04 07:34 |

"not ok (open)": FAILED / NO_ROWS / TRUNCATED calls, and in brackets how many of those stories have not succeeded on a later try (re-running the same command retries them).
