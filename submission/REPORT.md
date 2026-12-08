# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Kết quả và căn cứ chọn ngưỡng trên dev ở dưới. Kết quả và quyết định trên held-out chờ lần chạy sau khi khóa protocol. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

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
