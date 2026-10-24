# Kiểm tra cơ sở dữ liệu cho các hình

Sinh lại: `python manuscript/assets/scripts/generate_data_figures_vi.py`.
Số liệu và SHA-256 nguồn: `data_figures_audit.json`.
Caption để chèn vào bản thảo: `data_figures_captions_vi.tex`.

## Tải năm và thời lượng tải

- Nguồn: `data/eplus/hanoi.csv`, 8760 giờ, tải tuyệt đối W được đổi sang kW;
  không chuẩn hóa đỉnh, không thay bằng dữ liệu tổng hợp. Đây là đầu ra mô phỏng
  EnergyPlus, không phải dữ liệu đo hiện trường.
- Tải lớn nhất 766,36519 kW. Có 70 giờ (0,7991%), thuộc 37 ngày, vượt 650 kW;
  không có giờ vượt 880 kW. Trong 28 ngày đánh giá chỉ có 4 giờ thuộc 3 ngày vượt 650 kW.
- Phần tải vượt chiller: 1987,78325 kWh/năm, lớn nhất 301,19332 kWh/ngày;
  công suất cần bù cực đại 116,36519 kW. Đây là nhu cầu bù lý tưởng so với chiller
  chạy đủ công suất, không phải `unmet` sau khi TES/supervisor đã hoạt động.
- Có 39,5 giờ vượt chiller nằm trong cao điểm theo hàm `tou_period` hiện tại;
  tính đúng các mốc nửa giờ và Chủ nhật bằng lịch trong CSV.
- Đường thời lượng tải không chứng minh đủ dung lượng bể hoặc duy trì công suất TES:
  việc sắp xếp đã bỏ thứ tự thời gian. Cần kiểm tra SoC, P_phys, năng lượng và lịch nạp.
- Tần suất vượt ngưỡng giải thích tính thưa của tình huống cần bù tải, không tự chứng
  minh nhân quả về khả năng học `unmet` hoặc mức cải thiện của PCRL.

## Chia tập: chưa thể tuyên bố train/tuning/test độc lập

`src/evaluate.py` khai báo 12 ngày tuning và 28 ngày đánh giá, không giao nhau.
Nhưng `PCMStorageEnv.reset()` trong `src/environment/pcm_env.py` chọn ngẫu nhiên
trong toàn bộ `len(self.prices)` khi không truyền `options['day']`.
`PCRLAgent.make_env()`/`train()` không giới hạn danh sách ngày train.
Vì vậy, miền lấy mẫu train bao phủ cả 40 ngày tuning/evaluation.
Đây là đánh giá trên các ngày cố định trong miền train, chưa phải đánh giá trên
các ngày chưa từng xuất hiện. Không thể suy ngược chính xác các ngày đã gặp
trong mỗi checkpoint nếu thiếu log lấy mẫu.

Hình chia tập đã được xóa theo yêu cầu vì chưa đáp ứng điều kiện train/tuning/test độc lập.
Nếu muốn đánh giá holdout theo ngày, cần khóa tập train 325 ngày còn lại,
áp dụng thống nhất cho mọi agent và bộ chuẩn hóa, rồi huấn luyện/đánh giá lại.
Không đổi nhãn các checkpoint cũ thành kết quả holdout. Việc sửa giao thức và
huấn luyện lại chưa được thực hiện trong tác vụ vẽ hình này.
Tính không giao nhau cũng không đủ chứng minh việc chọn ngày đã diễn ra trước
khi xem kết quả; cần lưu giao thức và lịch sử thay đổi tương ứng.

## PCM: chỉ có thể vẽ quan hệ mô hình

`data/PCM/README.md` mô tả NIST/Cardiff là dữ liệu vận hành bể (HTF, lưu lượng,
SoC/đồng hồ đá), không phải bảng đo vật tính h(T), cp(T), k(T), fl(T).
`PCMModel._set_material()` đặt các hằng số; `_T_to_H`, `_apparent_heat_capacity`,
`_get_phase_fraction`, `_thermal_conductivity` xây các quan hệ từng đoạn.
Không có phép nội suy bảng vật liệu đo thực nghiệm để kiểm tra độ bám điểm đo.
Hình đặc tính PCM và dữ liệu đường cong phát sinh đã được xóa theo yêu cầu vì
chỉ mô tả quan hệ trong code, chưa có điểm đo vật tính thực nghiệm để đối chiếu.
Muốn có hình điểm đo–mô hình phải bổ sung dữ liệu vật tính có nguồn và đơn vị rõ ràng.

## Exp3 và Exp4: chưa lập hình kết quả chính thức

- `results/exp3_data_efficiency/exp3_data_efficiency.json`: một ngân sách 20000 bước,
  một seed, ba ngày đánh giá. Chưa có đường cong qua nhiều ngân sách.
- `src/experiments/exp3_data_efficiency.py`: mặc định 20000, 50000, 100000, 200000,
  400000 mẫu tương tác. Đây không phải mặc nhiên 25/50/75/100% bộ dữ liệu tải năm.
  Nếu dùng phần trăm, phải định nghĩa ngân sách tham chiếu và tính cả chi phí thu
  mẫu của surrogate, không quy đổi hoặc nội suy giả các điểm đang thiếu.
- `results/exp4_robustness/exp4_robustness.json` hiện chỉ lưu ba ngày đánh giá.
  Chưa dùng để xuất biểu đồ kết luận độ bền chính thức.
- Không khởi chạy các thí nghiệm dài hoặc thay đổi giao thức huấn luyện trong tác vụ này.
