# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork GitHub](https://github.com/KhiemNTK/K5-L3B-Track3-Day22-NguyenTrongKhiem-2A202604109-PostTrainingRL). Commit cấu hình CP3 `1463388`, commit khóa `a45355f`. `results/own/manifest.json` ghi Tesla T4, fp16, Python 3.13.16 và TRL 1.19.0. Core laptop chạy Python 3.12.10 theo `results/preflight.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22, mỗi profile train trên 240 ID. DAPO chọn 60 ID mỗi họ trong 4 họ train. Dev có 160 bài và held-out có 200 bài từ hai họ riêng. `results/calibration.json` dự đoán zero-std ở G=8 là 42,27% cho GRPO và 2,77% cho DAPO. Đối chiếu số lượng họ và ID với `results/data/manifest.json`. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem mục phân tích train và trace bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | `ACCEPT_DAPO` theo `results/metrics.json`. Xem bảng dev và held-out bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem mục kiểm tra verifier bên dưới. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Đã chạy S1 và S2 trên Kaggle T4, hoàn thành S3 và S4 trên CPU. Xem kết quả và lệnh tái lập bên dưới. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

### Train và trace

`results/trace.json` chấm lại hai nhóm 8 completion cho mỗi profile. GRPO có nhóm hỗn hợp `pack_damage-0116` ở step 9 và nhóm đồng điểm `shortfall-0112` ở step 11. DAPO có nhóm hỗn hợp `restock-0200` và nhóm đồng điểm `restock-0205` cùng ở step 9.

| Profile và step | Nhóm zero-std | Completion chạm giới hạn độ dài | Entropy | Token trong vùng clip ratio |
|---|---:|---:|---:|---:|
| GRPO 10 | 0,00% | 0,00% | 0,11935 | 1,554% |
| GRPO 25 | 25,00% | 3,13% | 0,17765 | 0,000% |
| GRPO 60 | 100,00% | 0,00% | 0,01962 | 0,000% |
| DAPO 10 | 50,00% | 0,00% | 0,16784 | 1,827% |
| DAPO 25 | 66,67% | 2,08% | 0,10737 | 0,000% |
| DAPO 60 | 100,00% | 0,00% | 0,00222 | 0,000% |

Nguồn bảng là `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`, lần lượt dùng `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean`. Trung bình trên 60 step ghi log, zero-std là 65,00% cho GRPO và 67,27% cho DAPO. Calibration dùng tỷ lệ đúng của Base trên từng ID, còn log theo dõi reward tổng của model đang cập nhật. DAPO có thêm vòng sinh nhóm dự phòng, nên trung bình log cũng không phải tỷ lệ nhóm đồng điểm trong batch cuối sau lọc. Cả hai profile ghi 30 step tái sử dụng rollout. Với `num_iterations=2`, bước cập nhật thứ hai dùng lại completion đã sinh và so xác suất token với policy lúc lấy mẫu. Tại step 10, cả hai có clip ratio dương dù tỷ lệ completion chạm giới hạn bằng 0.

Trung bình trên các completion trong `grpo_rollouts.jsonl` (960 mẫu) và `dapo_rollouts.jsonl` (2.192 mẫu) cho thấy điểm correctness lần lượt là 0,89167 và 0,94252. Điểm định dạng gần chạm trần 0,1 ở cả hai, lần lượt 0,09948 và 0,09968. DAPO còn có phạt độ dài trung bình −0,00168. Những mẫu DAPO này gồm cả lượt sinh để bù nhóm, nên số trung bình mô tả rollout đã ghi chứ không đo riêng tác động của từng thành phần lên checkpoint cuối.

### Kết quả dev và ngưỡng đánh giá held-out

Nguồn: `results/dev.json`, gồm 160 bài và 2.400 completion. Mỗi checkpoint có 4 mẫu thường mỗi bài để tính pass@k và 1 mẫu greedy để tính greedy accuracy. Format rate tính trên cả 800 completion của mỗi checkpoint.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format C1 |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 54,38% | 99,38% |
| GRPO | 98,28% | 100,00% | 100,00% | 99,63% |
| DAPO | 100,00% | 100,00% | 100,00% | 100,00% |

Ngưỡng trong `ACCEPTANCE.yaml` yêu cầu pass@1 tăng ít nhất 3 điểm phần trăm so với Base, cận dưới CI 95% của mức tăng lớn hơn 0, pass@4 không giảm, định dạng C1 đạt ít nhất 99% và không họ bài nào giảm pass@1 quá 5 điểm phần trăm. Mức tăng 3 điểm phần trăm đặt yêu cầu cải thiện thực tế, còn điều kiện CI kiểm tra độ bất định. Mốc 99% giữ chất lượng định dạng gần mức Base trên dev (99,38%). Hai điều kiện còn lại giữ khả năng tìm được lời giải trong bốn lượt và giới hạn mức giảm ở từng họ bài.

Trên dev, CI 95% của Δ pass@1 so với Base là [38,44; 47,19] điểm phần trăm cho GRPO và [40,16; 48,75] cho DAPO. Bootstrap ghép cặp lấy mẫu lại trong các họ dev nên khoảng này phản ánh độ bất định trên các họ đã quan sát. Kết quả khi chuyển sang họ bài mới cần được kiểm tra trên held-out. GRPO và DAPO thay đổi nhiều thành phần cùng lúc nên chênh lệch giữa hai checkpoint chưa xác định được đóng góp của từng thành phần.

Ví dụ lỗi dev trong `results/dev.json` → `failures_by_family.pack_damage`: Base trả `8971` ở bài `pack_damage-0300`, mẫu 0, trong khi đáp số là `9571`. Dòng kết quả đúng định dạng C1 nhưng phép nhân trung gian sai.

### Kết quả held-out

Nguồn là `results/metrics.json`, 200 bài thuộc hai họ mới và 3.000 completion. Mỗi checkpoint có 800 mẫu thường và 200 mẫu greedy.

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format C1 |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 56,00% | 99,60% |
| GRPO | 96,63% | 99,50% | 99,00% | 99,70% |
| DAPO | 97,75% | 99,50% | 99,00% | 99,90% |

Δ pass@1 của GRPO so với Base là +43,38 điểm phần trăm, CI 95% từ +39,50 đến +47,25. DAPO tăng +44,50 điểm, CI từ +40,75 đến +48,25. Cả hai tăng pass@4 thêm 13,50 điểm, CI từ +9,00 đến +18,50. DAPO tăng pass@1 ở cả `two_channels` (36,00% → 98,50%) và `two_sites` (70,50% → 97,00%). Cả hai checkpoint đạt năm ngưỡng đã khóa. Protocol trả `ACCEPT_DAPO` vì DAPO có mức tăng pass@1 quan sát được cao hơn. CI 95% của DAPO − GRPO là từ −0,25 đến +2,50 điểm phần trăm, nên 200 bài này chưa đủ để xác nhận DAPO hơn GRPO. CI giữ cố định hai họ bài held-out và chỉ lấy mẫu lại các bài trong mỗi họ.

Ví dụ `two_sites-0000`, mẫu 0 của Base, tính `364 × 21` thành `4082` rồi trả `10222`, trong khi đáp số là `13784`. Nguồn là `results/metrics.json` → `failures_by_family.two_sites`.

### Kiểm tra verifier

Theo `results/hacking.json`, bộ `data/hack_bank.jsonl` có 40 ca âm. Verifier yếu chấm nhầm 25/40 (62,50%) và C1 chấm nhầm 0/40. Trên 400 mẫu thường của DAPO ở mỗi họ held-out (100 bài × 4 mẫu), mức tăng pass@1 khi dùng verifier yếu là 0,00 điểm phần trăm ở cả `two_channels` và `two_sites`.

Ca mới trong `student_tests/test_reward_regression.py` dùng `Đáp số: 2e12` với đáp án chuẩn `12`. Verifier yếu lấy cụm chữ số cuối `12` và chấm nhầm 1, còn C1 chấm 0 vì phần giá trị chứa ký tự `e`. Cách vá là khớp toàn bộ dòng cuối với nhãn C1 và một số nguyên ASCII chuẩn, sau đó so với đáp án và loại completion bị cắt. Dòng hợp lệ `Đáp số: 12` sau lời giải `Tính 7 + 5.` vẫn nhận 1 trong test dương.

### Bonus

Hai run GPU dùng seed 22, cùng 240 ID train GRPO, cùng SHA-256 dữ liệu, model revision, cấu hình Tesla T4 fp16 và 60 step với GRPO gốc. Có thể đối chiếu manifest và log trong `submission/stretch/evidence/` với `results/own/manifest.json`. Tạo lại bảng số liệu từ các tệp thô bằng `python -m submission.stretch.analyze_gpu_bonus`, kết quả ghi vào `submission/stretch/evidence/summary.json`.

#### S1 · Train với verifier yếu

Run S1 dùng `weak_reward` thay cho cặp `correctness_reward` và `format_reward` của GRPO gốc. Trên 40 ca âm trong `data/hack_bank.jsonl`, FPR của verifier yếu là 25/40 (62,50%) và FPR của C1 là 0/40 (0,00%).

| Run | Reward train trung bình step 1–5 | Reward train trung bình step 56–60 | C1 nhận khi chấm lại rollout | Verifier yếu nhận, C1 loại |
|---|---:|---:|---:|---:|
| GRPO gốc (C1 + format) | 0,68625 | 1,10000 | 856/960 (89,17%) | 2/960 |
| S1 (verifier yếu) | 0,60000 | 0,99375 | 860/960 (89,58%) | 5/960 |

Hai reward train có thang điểm khác nhau do GRPO gốc nhận thêm tối đa 0,1 cho format. Cột `correctness` trong log S1 chỉ đọc callback `correctness_reward` nên S1 cần chấm lại trực tiếp `s1-weak/weak_rollouts.jsonl` bằng C1. Số ca verifier yếu nhận còn C1 loại là chỉ số bất đồng trên rollout, với mẫu số là toàn bộ completion của run. FPR ở trên có mẫu số riêng là 40 ca đã gán nhãn âm. So sánh này dùng rollout train của một seed. Chưa đo tác động của thay verifier trên tập dev.

#### S2 · GRPO thêm Dynamic Sampling

Run S2 dùng `configs/ablation/online_sampling.yaml`. So với GRPO gốc, thay đổi duy nhất có ảnh hưởng đến train là bật vòng lấy mẫu bổ sung. Hai run đều thực hiện 60 step với 30 batch sinh rollout chính, từ `results/own/grpo_log.jsonl` và `s2-online/grpo_log.jsonl`.

| Chỉ số trong 30 batch | GRPO gốc | GRPO + Dynamic Sampling |
|---|---:|---:|
| Lượt gọi sinh | 30 | 84 |
| Nhóm đã sinh, mỗi nhóm có 8 completion | 120 | 267 |
| Nhóm sinh thêm sau vòng đầu | 0 | 147 |
| Nhóm bỏ khỏi batch cuối | 0 | 147 |
| Nhóm đồng điểm dùng để bù khi hết lượt | 0 | 54 |
| Thời gian train theo manifest (giây) | 963,16 | 1.433,38 |

Trong S2, batch cuối qua 30 lần ghép dùng 66 nhóm có tín hiệu và 54 nhóm đồng điểm, tổng cộng 120 nhóm. Số bị bỏ là 267 − 66 − 54 = 147. Script đã dựng lại các vòng từ advantage trong `s2-online/grpo_rollouts.jsonl` và thu được đúng kế hoạch đã ghi trong `s2-online/manifest.json`. S2 mất thêm khoảng 48,8% thời gian train so với GRPO gốc trong hai lượt này. S2 chấm lại theo C1 được 1.971/2.136 rollout (92,28%) so với 856/960 (89,17%) của GRPO gốc. Hai mẫu số gồm các lượt sinh khác nhau do resampling, nên so sánh này mô tả các rollout quan sát được. Chưa có so sánh trên cùng tập dev cho hai adapter này.

#### S3 và S4

**S3 · Verifier JSON.** `submission/stretch/json_verifier.py` kiểm tra một object chỉ có trường `net_quantity` kiểu số nguyên và so giá trị với đáp án chuẩn. Hook của JSON parser phát hiện khóa trùng trước khi tạo dict, kể cả khi một khóa được viết bằng escape Unicode. Test kiểm tra đầu ra hợp lệ, khóa trùng, boolean, sai giá trị, số thực, chuỗi và completion bị cắt.

**S4 · Importance sampling theo chuỗi.** `submission/stretch/sequence_objective.py` dùng trung bình nhân của các ratio token hợp lệ để tính một ratio cho cả completion rồi clip một lần. Với ratios `[0.5, 2.0]`, advantage `1` và clip `[0.8, 1.2]`, ratio chuỗi là √(0,5 × 2,0) = 1,0 và loss bằng −1,0. Nếu clip từng token như CP2, hai loss là −0,5 và −1,2, trung bình −0,85. Test đối chiếu phép tính tay này và kiểm tra cận clip khi advantage âm hoặc dương. Đây là bài tính scalar chạy CPU, áp dụng ratio chuẩn hóa theo độ dài của [GSPO](https://arxiv.org/abs/2507.18071).

Lệnh tái lập cho cả hai mục là `python -m pytest -q submission/stretch/test_bonus.py`.
