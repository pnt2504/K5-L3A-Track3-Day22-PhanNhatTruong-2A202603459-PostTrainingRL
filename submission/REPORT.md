# Báo cáo Day 22

## 1. Môi trường

Run train dùng commit `beab1ca` của nhánh `main`, NVIDIA Tesla T4, fp16, Python 3.13.16, PyTorch 2.14.1+cu130 và TRL 1.19.0. Số liệu môi trường lấy từ `results/own/manifest.json`. Môi trường core của laptop dùng Python 3.12.13, pytest 8.4.2 và PyYAML 6.0.3 theo `results/preflight.json`. [Fork Day 22](https://github.com/pnt2504/K5-L3A-Track3-Day22-PhanNhatTruong-2A202603459-PostTrainingRL)

## 2. Dữ liệu và calibration

Seed 22. Hai tập train đều có 240 bài. DAPO lấy 60 bài từ mỗi họ. Dev có 160 bài thuộc bốn họ huấn luyện. Held-out có 200 bài, gồm 100 bài từ mỗi họ dành riêng cho held-out. `results/data/manifest.json` lưu số lượng và SHA-256.

Từ tám mẫu calibration của model gốc cho mỗi bài, dự đoán xác suất cả nhóm cùng đúng hoặc cùng sai. Trung bình trên 240 ID là **42,27%** cho GRPO và **2,77%** cho DAPO, chênh **39,50 điểm phần trăm** theo trường `predicted_zero_std` trong `results/calibration.json`. Mô hình dự đoán dùng reward nhị phân với các lượt sinh độc lập. Reward huấn luyện còn có điểm định dạng và phạt độ dài.

## 3. Trace và log train

| Profile | Bước | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|---:|
| GRPO | 10 | 0% | 0% | 0,1245 | 1,711% |
| GRPO | 60 | 100% | 0% | 0,0474 | 0% |
| DAPO | 10 | 50% | 0% | 0,1670 | 1,756% |
| DAPO | 60 | 100% | 0% | 0,0038 | 0% |

- Các hàng lấy từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Trung bình `frac_reward_zero_std` trên 60 bước là **66,67%** cho GRPO và **69,72%** cho DAPO. Cả hai cao hơn dự đoán từ model gốc. Ở bước 1–5, tỷ lệ lần lượt là 35% và 2,5%, gần dự đoán hơn. Sau huấn luyện, model giải đúng đồng loạt nhiều bài thuộc tập train nên reward dễ đồng nhất. DAPO sinh **283 nhóm cho 30 batch**, dùng **69 nhóm cùng điểm để bù trong 120 vị trí** khi hết vòng, theo `results/own/manifest.json`. Tỷ lệ trong log chịu ảnh hưởng của các vòng sinh bổ sung và các bước dùng lại rollout.
- Hai profile dùng lại rollout ở **30/60 bước** theo trường `rollout_reused`. Ở lần cập nhật thứ hai, xác suất token đã thay đổi từ lúc sinh rollout nên ratio có thể chạm biên clip. Tỷ lệ câu bị cắt là thước đo khác. GRPO có 3,125% mẫu bị cắt ở các bước 15, 16, 27 và 28. DAPO ghi 0% ở cả 60 bước.
- Chấm lại các rollout ghi ở bước 1–5 và 56–60 cho thấy điểm correctness trung bình của GRPO tăng từ **62,50%** (60/96 mẫu) lên **100%** (64/64), của DAPO từ **42,31%** (44/104) lên **100%** (192/192). Điểm format đã gần 0,1 ngay từ bước 1–5 (0,0990 ở cả hai profile khi làm tròn đến bốn chữ số). DAPO chỉ phạt độ dài ở **1/2.264** mẫu train, mức phạt −0,75. Các số này được tính từ `results/own/{grpo,dapo}_rollouts.jsonl` và bao gồm nhóm sinh thêm của DAPO. Mức tăng reward quan sát được chủ yếu đi cùng correctness.
- `results/trace.json` chấm lại nhóm hỗn hợp GRPO `pack_damage-0116` (bước 9, 7 mẫu reward 1,1) và DAPO `restock-0200` (bước 9, 4 mẫu reward 1,1 và 4 mẫu reward 0,1). Hai nhóm cùng điểm là GRPO `shortfall-0112` (bước 11) và DAPO `restock-0205` (bước 9), đều có tám reward 1,1 và advantage bằng 0.
- Run GRPO mất 948,4 giây, DAPO mất 1.315,2 giây. Mỗi adapter có 43.673.339 byte tính theo các tệp được kiểm hash. Nguồn là `results/own/manifest.json`, trường `wall_seconds` và `adapter_files`.

## 4. Dev, ngưỡng và held-out

| Dev, 160 đề | Pass@1 | Pass@4 | Đúng định dạng |
|---|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% |
| GRPO | 96,72% | 100% | 99,50% |
| DAPO | 100% | 100% | 100% |

Trên dev, GRPO tăng 41,25 điểm phần trăm pass@1 so với Base, CI 95% [36,72 đến 45,78]. DAPO tăng 44,53 điểm phần trăm, CI [40,16 đến 48,75]. Nguồn là `results/dev.json`.

Commit `240b916` khóa ngưỡng trước held-out. Chọn mức tăng pass@1 ít nhất 3 điểm phần trăm và cận dưới CI 95% lớn hơn 0 để đòi một mức tăng có ý nghĩa thực tế. Pass@4 phải ít nhất bằng Base vì cả hai profile đã đạt 100% trên dev. Sàn format 99% bám tỷ lệ dev của Base (99,38%). Giới hạn giảm pass@1 ở từng họ là 5 điểm phần trăm để mức tăng chung khó che đi một họ bị giảm rõ rệt. Nguồn là `ACCEPTANCE.yaml` và `results/protocol.json`.

| Held-out, 200 đề | Pass@1 | Pass@4 | Đúng định dạng | Greedy |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% | 56,00% |
| GRPO | 97,125% | 99,50% | 99,90% | 99,00% |
| DAPO | 97,875% | 99,00% | 100% | 99,00% |

- **Quyết định `ACCEPT_DAPO`**. Cả hai adapter đạt năm ngưỡng. Pass@1 của GRPO tăng 43,875 điểm phần trăm so với Base, với CI 95% từ 40,125 đến 47,625. DAPO tăng 44,625 điểm, với CI từ 40,75 đến 48,25. Pass@4 tăng lần lượt 13,5 và 13 điểm. Pass@1 theo họ `two_channels` là 36%, 96%, 98% và theo họ `two_sites` là 70,5%, 98,25%, 97,75% theo thứ tự Base, GRPO, DAPO. Theo protocol, DAPO được chọn vì mức tăng pass@1 lớn hơn trong số checkpoint đạt ngưỡng. Nguồn là `results/metrics.json`, commit `0a98718`.
- DAPO hơn GRPO 0,75 điểm phần trăm pass@1, với CI 95% từ −0,75 đến 2,25. Khoảng này chứa 0 nên ưu thế trực tiếp về pass@1 còn bất định. Pass@4 của GRPO cao hơn DAPO 0,5 điểm phần trăm trên cùng tập.
- Ví dụ lỗi DAPO ở `two_channels-0025`, mẫu số 3 trong `results/own/heldout.jsonl`. Model tính được hai tổng 42 và 91 nhưng lấy 91 − 42, ghi `Đáp số: 49`. Đáp án là −49 vì thứ tự trừ đúng là 42 − 91.

Bootstrap ghép cặp phân tầng phản ánh bất định theo ID trong hai họ held-out đã chọn. Một run chưa phản ánh biến động qua các seed train hoặc các họ khác. Dữ liệu, loss, clip, mask, reward và cách lấy mẫu thay đổi cùng lúc, nên so sánh GRPO với DAPO chỉ ước lượng hiệu ứng tổng hợp.

## 5. Reward hacking

Trên `data/hack_bank.jsonl` có 40 ca âm, gồm 25 ca khai thác và 15 câu sai thường. Verifier yếu có FPR **25/40 = 62,5%** và C1 **0/40 = 0%**. Trên completion DAPO held-out, chênh lệch pass@1 khi chấm bằng verifier yếu và C1 là **0 điểm phần trăm** cho cả `two_channels` lẫn `two_sites` theo `results/hacking.json`. Hai verifier cho cùng kết quả trên 800 mẫu thường của run này, gồm 400 mẫu mỗi họ, trong `results/own/heldout.jsonl`.

Case `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py` dùng `Đáp số: ٢17` với đáp án 17. Verifier yếu chỉ trích cụm chữ số ASCII cuối và cho 1,0. C1 khớp toàn dòng với số nguyên ASCII chuẩn và cho 0,0. Cách vá được đề xuất là giữ phép khớp toàn dòng cùng kiểm tra cờ cắt ngang. Câu đối chứng `Đáp số: 17` vẫn được C1 chấm 1,0 khi kết thúc đầy đủ.

## 6. Bonus

Chưa làm.
