# Dự đoán trước khi đo (Lê Hải Bắc)

## Task 2 · Thứ tự prompt — ghi lúc 2026-12-08 21:19 (+07)

Layout B (token giờ ở đầu prompt) chậm hơn A khoảng 5–10× về TTFT. `--cache-reuse 256` không cứu được B.

## Task 3 · Gate — ghi lúc 2026-12-08 21:19 (+07), trước khi chạy `steps/3_quant.py`

`max_mean_kld` 0.10 · `min_same_top_pct` 85 · `max_vi_drop_pts` 5 (xem `submission/gate.json`).

## Task 4 · Open-loop sweep — ghi lúc 2026-12-08 21:50 (+07), trước khi chạy `steps/4_sweep.py`

SLO: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Dự đoán: `-np 2` cho knee cao nhất (thêm 1 slot giúp gom batch; 4 slot làm ITL vượt 100 ms trên CPU).
