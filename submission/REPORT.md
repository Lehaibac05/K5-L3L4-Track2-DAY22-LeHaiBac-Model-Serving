# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Lê Hải Bắc · Máy: laptop AMD Ryzen 7 5700U (8 nhân / 16 luồng), RAM 16 GB, GPU tích hợp Radeon (không dùng: chạy bản CPU), Windows 11, cắm sạc · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, bản build sẵn win-cpu-x64, llama-server)
Model: Qwen3-1.7B (tier 8gb; đề bài dùng Qwen3-8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server với **Qwen3-1.7B-Q4_K_M**, prompt đặt khối system + tool cố định ở đầu. Bản Q4_K_M **qua gate** (KLD 0,0208, top-1 89,7 %, 22/30 câu tiếng Việt) và nhanh nhất ở cả decode (23,3 t/s) lẫn prefill. Nhưng ở SLO đã ghi trước (TTFT p95 ≤ 2 s, ITL ≤ 100 ms), **không có knee với mức `-np` nào**: ngay ở mức tải thấp nhất 0,094 req/s, p95 TTFT đã là 9,95 s (`-np 1`), 11,73 s (`-np 2`), 7,14 s (`-np 4`), goodput lớn nhất chỉ 0,020–0,021 req/s. Nếu buộc phải chạy trên laptop này thì `-np 4` cho p95 TTFT thấp nhất và xong nhiều request nhất (0,25 req/s ở mức 0,282), đổi lại ITL p50 khoảng 0,2–0,25 s, gấp 2–2,5 lần SLO. Kết luận thật: laptop chỉ có CPU này **không phục vụ được** Trợ lý Vận hành LogiX dưới SLO 2 s; cần GPU hoặc nới SLO.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 (không mức nào đạt SLO) | `results/sweep.json` |
| Knee dưới SLO (req/s) | không có (`knee_rate` = null cho `-np` 1, 2, 4) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Qwen3-0.6B và 1.7B: 114.688 B (28 × 8 × 128); Qwen3-4B và 8B: 147.456 B (36 × 8 × 128); Qwen3-14B: 163.840 B (40 × 8 × 128). Ở `-c 4096` với Qwen3-1.7B-Q4_K_M: KV f16 tính **448,00 MiB**, llama-server báo **448,0 MiB**; KV q8_0 tính 238,00 MiB, server báo 238,0 MiB. Lệch **0,00 %**: Qwen3 là attention chuẩn (GQA, 8 KV head), không có sliding window hay layer tuyến tính, nên mỗi layer giữ đủ K và V cho mọi token, và công thức đúng nguyên. KV không phụ thuộc bản quant của trọng số (Q4_K_M hay Q8_0 cho cùng số), chỉ phụ thuộc `--cache-type`.

## 2 · Thứ tự prompt

Dự đoán trước khi đo (ghi trong `submission/predictions.md` lúc 21:19): B chậm hơn A khoảng 5–10 lần, `--cache-reuse 256` không cứu được B.

Đo 20 lượt mỗi biến thể, `-np 1`, Qwen3-1.7B-Q4_K_M (đo lại lúc 23:36 khi máy rảnh, không có việc gì chạy cùng):

| Biến thể | TTFT trung vị (ms) | prompt_n (tính lại) | cache_n (lấy từ cache) |
|---|---|---|---|
| A · reuse 0 | 2189 | 42,5 | 2990 |
| B · reuse 0 | 38446 | 3018,5 | 14 |
| B · reuse 256 | 37133 | 3018,5 | 14 |

A giữ khối cố định ở đầu nên prefix cache khớp gần hết (2990 token từ cache, chỉ tính lại khoảng 42 token). B đổi token giờ ở đầu, nên chỉ khớp được 14 token đầu và phải tính lại khoảng 3018 token mỗi lượt. Kết quả là B chậm hơn A khoảng **18 lần**, nhiều hơn dự đoán 5–10 lần: trên CPU, prefill chỉ khoảng 78 token/s (3018 token / 38,4 s), nên mỗi token phải tính lại rất đắt. `--cache-reuse 256` **không** cứu được B (37133 so với 38446 ms, cache_n vẫn 14): trong b12977, vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên một token giờ đã đổi ở đầu chặn mọi khớp phía sau. Dự đoán đúng về hướng và về reuse, nhưng đánh giá thấp mức chênh. Thí nghiệm `--trim-demo` không chạy (B mất khoảng 40 s mỗi lượt trên máy này).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 21:19, trước khi đo lúc 22:02): mean KLD ≤ 0,10; trùng token đầu (top-1) ≥ 85 %; tụt điểm tiếng Việt ≤ 5 điểm % so với BF16. Lý do: model 1.7B nhạy với quant hơn 8B nên lấy mức nới của khoảng gợi ý; 5 điểm trên 30 câu là chênh nhỏ nhất đáng tin.

Base logits tự tính từ Qwen3-1.7B-BF16 (`--base-model`, `-c 512`, 8 chunk), llama-bench `-p 512 -n 128` lặp 5 lần:

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 23.3 ± 1.4 | 101 ± 2.6 | 0.0208 | 89.66 | 22 | qua |
| Qwen3-1.7B-Q8_0 | 1.71 | 15.9 ± 0.2 | 52 ± 1.4 | 0.0024 | 96.72 | 22 | qua |
| Qwen3-1.7B-BF16 (mốc) | 3.21 | 8.7 ± 0.1 | 70 ± 1.0 | 0 | 100 | 20 | qua |

Quant tăng tốc **decode** rõ rệt (8,7 → 15,9 → 23,3 t/s), vì decode bị giới hạn bởi băng thông bộ nhớ: file càng nhỏ thì mỗi token phải đọc càng ít byte. Về **prefill**, trên máy này kết quả không khớp nhận định "quant không tăng tốc prefill": Q4_K_M nhanh nhất (101 t/s), nhưng Q8_0 (52 t/s) lại chậm hơn BF16 (70 t/s). Trên CPU, prefill bị giới hạn bởi sức tính và phụ thuộc kernel của từng kiểu dữ liệu, không theo kích thước file; nguyên nhân cụ thể chưa kiểm. Cả hai bản quant qua cả hai cửa đã đo; Q4_K_M sát ngưỡng top-1 hơn (89,66 % so với 85 %). Bản quant đạt 22/30 câu tiếng Việt, cao hơn BF16 (20/30), nên mức "tụt" là −6,7 điểm %: 30 câu không đủ phân biệt chênh 2 câu, chỉ đủ thấy chênh lớn.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Dự đoán trước khi đo (ghi trong `submission/predictions.md` lúc 21:50): `-np 2` cho knee cao nhất.

Open-loop Poisson, 20 request mỗi mức, cùng một chuỗi đến (seed 22) cho mọi mức, mỗi request cùng độ dài (`ignore_eos`, `--n-predict 32`, `-c = 4096 × -np`), mọi slot được warm-up để prefix chung đã nằm trong cache từng slot. Lần chạy đầu với rate tự chọn dừng sau 1 mức (p95 TTFT đã vượt 2,5 × SLO), nên chạy lại với `--rates 0.094 0.141 0.188 0.235 0.282 --stop-factor 100` để đủ 5 mức mỗi đường; SLO giữ nguyên 2 s.

| rate (req/s) | p95 TTFT `-np 1` | `-np 2` | `-np 4` | ITL p50 `-np 1` / 2 / 4 (ms) |
|---|---|---|---|---|
| 0.094 | 9.95 s | 11.73 s | 7.14 s | 86 / 215 / 194 |
| 0.141 | 11.02 s | 14.37 s | 6.39 s | 84 / 241 / 198 |
| 0.188 | 15.28 s | 16.91 s | 5.01 s | 84 / 235 / 251 |
| 0.235 | 22.60 s | 22.43 s | 2.97 s | 89 / 231 / 233 |
| 0.282 | 25.27 s (hàng chờ dài ra, 3 lỗi) | 17.59 s | 2.72 s | 85 / 207 / 250 |

**Knee: không có ở cả ba đường** (`knee_rate` = null). Lý do: ngay cả khi tải nhẹ, TTFT trung vị đã khoảng 2,6 s (`-np 1`, 0,094 req/s: 2,60 s), cùng cỡ với TTFT của layout A ở task 2 (2189 ms). Phần prompt riêng của mỗi request phải prefill trên CPU nên một request đã sát hoặc vượt 2 s trước khi có hàng chờ. Goodput lớn nhất: `-np 1` 0,020, `-np 2` 0, `-np 4` 0,021 req/s.

Giá của việc thêm slot: ITL p50 tăng từ 86 ms (`-np 1`, đạt SLO ITL) lên 215 ms (`-np 2`) và 194 ms (`-np 4`). Các slot chia nhau cùng 8 nhân CPU nên mỗi bước decode chậm đi. Đổi lại, `-np 4` giữ p95 TTFT thấp hơn hẳn, vì request mới không phải chờ request trước decode xong, và xong được nhiều request nhất (0,25 req/s ở mức 0,282, so với 0,17 của `-np 1` khi hàng chờ đã dài ra). p95 TTFT của `-np 4` giảm khi rate tăng (7,14 → 2,72 s) là bất thường. Có thể do các mức chạy theo thứ tự rate tăng dần nên cache và máy "ấm" dần, hoặc do răng cưa của 20 request; chưa kiểm.

So với dự đoán: dự đoán `-np 2` tốt nhất là **sai**. Trên máy này `-np 2` tệ nhất: ITL gấp đôi mà p95 TTFT không cải thiện so với `-np 1`. Không đường nào có knee dưới SLO.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề:** Qwen3-1.7B thay vì Qwen3-8B (máy chỉ chạy CPU; 8B có trọng số lớn gấp vài lần nên sẽ chậm hơn nhiều, chưa đo). Với 8B, kết luận "không đạt SLO" càng chắc hơn. Base logits KLD tự tính từ bản Qwen3-1.7B-BF16 (tải từ repo unsloth, sha256 khớp), không phải file của GV.
- **Chỉ CPU:** dùng bản llama.cpp win-cpu-x64, không thử Vulkan với GPU Radeon tích hợp; số có thể khác nếu offload lên iGPU.
- **Môi trường đo:** máy cắm sạc, chế độ nguồn Balanced, VS Code và Claude Code vẫn mở trong lúc đo. Lần đo task 2 đầu tiên chạy trong lúc đang tải file model nên đã bỏ; số trong báo cáo là lần đo lại khi máy rảnh. Lần đầu cho cùng kết luận (B chậm hơn A hơn 10 lần, reuse không cứu được B).
- **Số lần lặp:** 20 request mỗi mức rate, nên p95 là giá trị thứ 19 trong 20, dễ răng cưa. llama-bench lặp 5 lần.
- **KLD:** 8 chunk × 512 token, văn bản LogiX tự sinh: nhỏ.
- **Tiếng Việt:** 30 task, chỉ đủ thấy chênh lệch lớn (BF16 thua quant 2 câu là nhiễu).
- **Chưa đo:** cửa 2 (context dài); `--trim-demo` của task 2.
- **Task 4:** chạy lại với `--rates` tự chọn (trong dải script tự chọn ở lần đầu) và `--stop-factor 100`, vì lần đầu mỗi đường chỉ có 1 mức. SLO không đổi.
- **Sửa code cho Windows:** `servekit/server.py`, `llama_server()` dùng `proc.terminate()` thay cho `send_signal(SIGINT)` khi `os.name == "nt"` (Windows `Popen.send_signal` không nhận SIGINT); macOS/Linux giữ nguyên. Thêm thư mục llama.cpp vào `PATH` thay vì dùng `LLAMA_BIN_DIR`.
- **Không chạy được 40 test** (`python -m pytest -q tests`): máy không có pytest và lab cấm `pip install`.
