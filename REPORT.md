# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (trọng số COCO, dùng xuyên suốt baseline và các vòng `round0`, `round1`, `round2` với cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, tổng 105 box — `car`: 79, `truck`: 16, `pedestrian`: 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng lệnh `python3 tools/al.py init --seed 42` để lấy mẫu 20 ảnh từ `data/pool/images/` rải đều qua các đoạn ghi và đảm bảo khoảng cách thời gian tối thiểu 3 giây giữa hai ảnh cùng đoạn. Cách này giúp tập train khởi đầu đa dạng tình huống giao thông, tránh lặp khung hình gần giống nhau và giúp tái lập được thí nghiệm.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng nhất quán theo `docs/GUIDELINE.md`. Với trường hợp rơ-moóc khung lưới che gần hết xe kéo phía trước (ví dụ `d19_075.jpg`), bỏ hẳn rơ-moóc và không vẽ box cho xe kéo nếu không nhìn thấy đủ phần thân/cabin để xác định chắc chắn lớp `car` hay `truck`.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.774 | 0.837 | 0.781 | 0.808 | 0.881 | 0.700 | 0.741 |
| round0 | 20 | 0.606 | 0.881 | 0.705 | 0.783 | 0.894 | 0.495 | 0.429 |
| round1 | 35 | 0.703 | 0.833 | 0.810 | 0.821 | 0.916 | 0.510 | 0.684 |
| round2 | 50 | 0.751 | 0.786 | 0.838 | 0.811 | 0.918 | 0.564 | 0.769 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 4 / 4 / 19 / 10 | `d19_075.jpg` (độ bất định `0.9594`): chính giữa có rơ-moóc khung lưới ngược sáng tối màu dễ gây nhầm với xe tải, bên trái có xe bán tải trắng (`car`) chồng lên xe con và xe tải thùng ở phía sau. |
| round2 | 15 / 15 | 34 / 12 / 3 / 14 / 4 | `d19_192.jpg` (độ bất định `0.9213`): có người đi bộ đứng sát cột đèn giao thông bên phải, dãy xe và xe tải chồng chéo ở phía xa làn ngang, kèm xe bị cắt ở mép trái. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - Ở `round0` (chỉ 20 ảnh train: 35 `car`, 5 `truck`, 1 `pedestrian`), mAP50 giảm mạnh từ `0.774` (baseline) xuống `0.606` vì dữ liệu quá ít ở hai lớp thiểu số (`truck` tụt còn `0.495`, `pedestrian` còn `0.429`), trong khi `car` đã tăng nhẹ từ `0.881` lên `0.894`.
  - Sau hai vòng active learning (`round1` → `round2`, tổng 50 ảnh), mAP50 hồi phục liên tục từ `0.606` → `0.703` → `0.751`, Recall tăng mạnh lên `0.838` (vượt baseline `0.781`) và F1 đạt `0.821` ở `round1`, `0.811` ở `round2` (đều vượt baseline `0.808`).
  - Xét theo từng lớp ở `round2` so với baseline: `car` (`0.918` vs `0.881`, +0.037) và `pedestrian` (`0.769` vs `0.741`, +0.028) đều **vượt baseline**, trong khi `truck` (`0.564` vs `0.700`, −0.136) vẫn thấp hơn nên kéo mAP50 chung chưa vượt baseline.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất**: `pedestrian`, tăng +0.340 AP50 từ `round0` (`0.429`) lên `round2` (`0.769`). Nguyên nhân là `round0` chỉ có đúng 1 box `pedestrian`, nhưng nhờ active learning ưu tiên chọn ảnh model phân vân, `round2` đã bổ sung thêm 9 box `pedestrian` (nâng tổng số mẫu train lên 12 box).
  - **Kém nhất**: `truck` (AP50 đạt `0.564`, Precision chỉ `0.524` với 10 FP và 5 FN ở `round2`). Nguyên nhân là số mẫu `truck` còn ít (22 box trên 50 ảnh), hình dáng đa dạng (xe tải thùng, van thân kín, xe tải xa bị che) và ranh giới giữa van giao hàng thân kín (`truck`) với xe bán tải/van chở người (`car`) dễ gây nhầm lẫn.
- **Lỗi theo ID ảnh (trên `round2`)**:
  - **Ví dụ bỏ sót (FN)**: `d19_266.jpg` — bỏ sót người đang cúi lấy hành lý sau cốp xe (tọa độ `(277, 145, 298, 189)`) và người đứng khuất phía sau (`(311, 138, 322, 159)`). *Giả thuyết*: nhóm người đứng sát nhau trong vùng tối, tư thế cúi làm biến dạng hình dáng người đứng thẳng và bị che khuất một phần, trong khi tập train mới có 12 box `pedestrian`.
  - **Ví dụ nhận nhầm (FP)**: `d19_024.jpg` — xe van giao hàng thân kín màu trắng (`truck` tại `(82, 148, 112, 170)`) bị model dự đoán nhầm thành `car` với độ tin cậy `0.669` (vừa tạo FP cho `car` vừa tạo FN cho `truck`). *Giả thuyết*: xe van bị xe con phía trước che một phần thân kín, góc nhìn trực diện phần đầu rất giống xe con/SUV và model chưa đủ mẫu van thân kín ở xa.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh `round0` chọn ngẫu nhiên có mật độ vật thể thấp hơn rõ rệt (41 box / 20 ảnh, trung bình ~2,05 box/ảnh) và gần như không có `pedestrian` (chỉ 1 box).
  - Ảnh do model chọn ở `round1` (73 box / 15 ảnh, ~4,87 box/ảnh) và `round2` (63 box / 15 ảnh, ~4,20 box/ảnh) tập trung vào các khung hình đông vật thể, có che khuất, ngược sáng hoặc chứa lớp thiểu số (`truck`, `pedestrian`), giúp mỗi ảnh gán nhãn mang lại nhiều thông tin học hơn. Ngoài ra số box phải xóa giảm từ 10 (vòng 1) xuống 4 (vòng 2) và số box phải thêm giảm từ 19 xuống 14, cho thấy pre-label ngày càng sát hơn.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi**: Kích thước bộ test rất nhỏ, đặc biệt `pedestrian` chỉ có 10 box và `truck` có 16 box, nên chỉ cần thay đổi 1–2 dự đoán đúng/sai là AP50 và mAP50 dao động mạnh. Ngoài ra, 30 ảnh lấy từ chỉ 3 đoạn ghi có điều kiện ánh sáng và bối cảnh lặp lại (ban ngày, đường phố tương đồng), nên điểm test chưa phản ánh đầy đủ khả năng tổng quát hóa sang trời tối, mưa hoặc góc camera khác.
- **Điểm dừng và hướng làm tiếp nếu có thêm hai giờ**: Tôi dừng ở `round2` (50 ảnh train) vì đã hoàn thành đủ hai vòng active learning theo mục tiêu bài, thấy rõ xu hướng cải thiện liên tục trên cả ba lớp (`0.606` → `0.703` → `0.751`) và `car`, `pedestrian` đều đã vượt baseline. Nếu có thêm hai giờ, tôi sẽ chạy thêm `round3` (tập trung rà kỹ các trường hợp `truck` / van thân kín và người ở vùng tối), tăng số ảnh test từ nhiều đoạn ghi đa dạng hơn để giảm phương sai phép đo, và thử tinh chỉnh siêu tham số/augmentation (như tăng cường ánh sáng/độ tương phản) trên một tập validation tách biệt thay vì chọn bằng điểm test.
