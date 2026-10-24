# Script da bi thay the (ban v2)

| Script cu | Thay bang | Ly do |
|---|---|---|
| `src/evaluate_ablation.py` | `src/experiments/exp2_ablation.py` | Ban cu KHONG huan luyen lai, chi bat/tat safety projection luc danh gia. Projection la mot phan cua qua trinh HOC (no doi phan phoi trang thai ma tac tu gap), nen tat no luc danh gia khong tra loi duoc cau hoi "co che nay dong gop bao nhieu vao viec hoc". Ban moi huan luyen du 4 o x >= 5 seed. |
| `src/train_stability_test.py` | `src/train_lambda_sweep.py` (nhieu seed) va `src/experiments/run_stage1.py` | Chuc nang "chay nhieu seed, bao cao mean/std" nay da la mac dinh cua ca hai script tren, khong can script rieng. |
| `src/eval_sac.py` | `src/evaluate.py` | Ban cu danh gia rieng nhanh SAC. Nay `evaluate.py` tu nhan dien thuat toan cua model chinh. |

Cac ket qua chay tren he thong v1 nam o `results/_archive_v1/` (khong dung lai
duoc: khong gian quan sat da doi tu 9 sang 12 chieu moi khung, va vat ly moi
truong da khac).
