# Kiểm chứng ANSYS Fluent 2D — bảng hợp nhất

Ngưỡng tham chiếu **khoá trước** trong `src/validation/fluent_case.py` (`THRESH`), không phải cờ PASS chọn sau khi nhìn số liệu:

- lệch mặt phân giới `|front|` < **5.0 %**
- sai số nhiệt độ `RMSE T` < **1.0 °C**
- mất cân bằng năng lượng < **1.0 %**
- độc lập bước thời gian < **1.0 %**

| Ca | Mục đích | ρ (kg/m³) | Ảnh | `|front|` lớn nhất (%) | `RMSE T` lớn nhất (°C) | mất cân bằng lớn nhất (%) | Đạt ngưỡng |
|---|---|---|---|---|---|---|---|
| Ca chính | số liệu kiểm chứng chính | 1000 | 12 | 0.60 | 0.11 | 0.24 | ĐẠT |
| Hội tụ lưới (200×8) | nghiệm không phụ thuộc lưới | 1000 | 12 | 3.84 | 0.09 | — | ĐẠT (thiếu kiểm năng lượng) |
| Độc lập bước thời gian (Δt ×2) | nghiệm không phụ thuộc bước thời gian | 1000 | 10 | 0.55 | 0.07 | 0.24 | ĐẠT |
| Hằng số vùng nhão ×0,1 | chứng minh bài toán thuần dẫn nhiệt | 1000 | 12 | 0.60 | 0.11 | 0.24 | ĐẠT |
| Khối lượng riêng đá thật (917) | kiểm dự đoán lệch mặt phân giới do đổi khối lượng riêng | 917 | 12 | 5.59 | 0.10 | 0.25 | **KHÔNG** (xem ghi chú) |

## Độc lập lưới và bước thời gian (so chéo giữa các ca)

Lệch vị trí mặt phân giới so với ca chính, tại hai mốc thời gian:

| Ca | tại 200 s (%) | tại 1800 s (%) | Ngưỡng | Đạt |
|---|---|---|---|---|
| Độc lập bước thời gian (Δt ×2) | 0.029 | 0.066 | < 1 % | ĐẠT |
| Hội tụ lưới (200×8) | 0.917 | 0.002 | < 1 % | ĐẠT |
| Hằng số vùng nhão ×0,1 | 0.000 | 0.000 | < 5 % | ĐẠT |
| Khối lượng riêng đá thật (917) | 4.770 | 4.458 | < 5 % | ĐẠT |

## Ghi chú về các ô không đạt ngưỡng

**Khối lượng riêng đá thật (917)** — `|front|` lớn nhất 5.59 % so với ngưỡng 5 %.

Đây là ca **cố ý** đổi khối lượng riêng pha rắn từ 1000 sang 917 kg/m³ (giá trị thật của nước đá) để kiểm một **dự đoán đã nêu trước**: mặt phân giới phải dịch khoảng +4,3 %. Đo được 4.77 % tại 200 s và 4.46 % tại 1800 s — đúng hướng và đúng độ lớn đã dự đoán.

Vì vậy con số vượt ngưỡng ở đây **không phải sai số của mô hình**: ngưỡng 5 % được đặt cho ca có cùng tham số vật liệu, còn ca này cố tình đổi tham số. Ô này nên đọc là *xác nhận một dự đoán định lượng*, không phải một phép kiểm chứng thất bại. Ngưỡng không được nới ra để nó "đạt".

## Thư mục bị loại khỏi bảng (có chủ đích)

- **`noisy/`** (có trên đĩa) — không tồn tại `data/ansys/noisy/`; mặt phân giới trùng với twin tới 7 chữ số thập phân nên đây là số liệu tự sinh từ twin, không phải nghiệm Fluent độc lập. Giữ lại trên đĩa nhưng **không** được trích vào bài như một ca kiểm chứng.

Nguồn: `results\validation_fluent` — sinh lại bằng `python -m src.validation.fluent_table`.
