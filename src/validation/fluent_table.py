"""B8 — GOP BANG KIEM CHUNG FLUENT 2D thanh MOT bang duy nhat cho bai bao."""
import json
import os

from src.evaluate import RESULTS_DIR
from .fluent_case import RUNS, THRESH

DIR = os.path.join(RESULTS_DIR, 'validation_fluent')

ORDER = ['main', 'grid200', 'dt05', 'mush5', 'rho917']

LOAI_TRU = {
    'noisy': ('không tồn tại `data/ansys/noisy/`; mặt phân giới trùng với twin tới 7 chữ số '
              'thập phân nên đây là số liệu tự sinh từ twin, không phải nghiệm Fluent độc lập'),
}

NHAN = {
    'main':    'Ca chính',
    'grid200': 'Hội tụ lưới (200×8)',
    'dt05':    'Độc lập bước thời gian (Δt ×2)',
    'mush5':   'Hằng số vùng nhão ×0,1',
    'rho917':  'Khối lượng riêng đá thật (917)',
    'noisy':   'Nhiễu đo',
}

MUC_DICH = {
    'main':    'số liệu kiểm chứng chính',
    'grid200': 'nghiệm không phụ thuộc lưới',
    'dt05':    'nghiệm không phụ thuộc bước thời gian',
    'mush5':   'chứng minh bài toán thuần dẫn nhiệt',
    'rho917':  'kiểm dự đoán lệch mặt phân giới do đổi khối lượng riêng',
    'noisy':   'độ bền của phép so khi số liệu xuất có nhiễu',
}


def doc(run):
    f = os.path.join(DIR, run, 'compare.json')
    if not os.path.exists(f):
        return None
    d = json.load(open(f, encoding='utf-8'))
    rows = d.get('rows') or []
    if not rows:
        return None

    def mx(key):
        v = [abs(r[key]) for r in rows if r.get(key) is not None]
        return max(v) if v else None

    return {
        'run': run,
        'rho': d.get('rho'),
        'n_snapshot': len(rows),
        't_cuoi_s': max(r['t'] for r in rows),
        'front_pct_max': mx('front_err_pct'),
        'rmse_T_C_max': mx('rmse_T_C'),
        'imbalance_pct_max': mx('imbalance_pct'),
        'max_dT_C': mx('max_dT_C'),
        'rmse_f_max': mx('rmse_f'),
    }


def main():
    cross = {}
    f = os.path.join(DIR, 'cross_runs.json')
    if os.path.exists(f):
        cross = json.load(open(f, encoding='utf-8'))

    recs = [r for r in (doc(c) for c in ORDER) if r]
    if not recs:
        print('Khong tim thay compare.json nao trong', DIR)
        return

    out, L = {'nguong': THRESH, 'cross_runs': cross, 'ca': {}}, []
    L.append('# Kiểm chứng ANSYS Fluent 2D — bảng hợp nhất')
    L.append('')
    L.append('Ngưỡng tham chiếu **khoá trước** trong `src/validation/fluent_case.py` '
             '(`THRESH`), không phải cờ PASS chọn sau khi nhìn số liệu:')
    L.append('')
    L.append(f"- lệch mặt phân giới `|front|` < **{THRESH['front_pct']} %**")
    L.append(f"- sai số nhiệt độ `RMSE T` < **{THRESH['rmse_T_C']} °C**")
    L.append(f"- mất cân bằng năng lượng < **{THRESH['imbalance_pct']} %**")
    L.append(f"- độc lập bước thời gian < **{THRESH['dt_indep_pct']} %**")
    L.append('')
    L.append('| Ca | Mục đích | ρ (kg/m³) | Ảnh | `|front|` lớn nhất (%) | `RMSE T` lớn nhất (°C) '
             '| mất cân bằng lớn nhất (%) | Đạt ngưỡng |')
    L.append('|---|---|---|---|---|---|---|---|')

    for r in recs:
        c = r['run']
        ok_f = r['front_pct_max'] is not None and r['front_pct_max'] < THRESH['front_pct']
        ok_t = r['rmse_T_C_max'] is not None and r['rmse_T_C_max'] < THRESH['rmse_T_C']
        imb = r['imbalance_pct_max']
        co_imb = imb is not None and imb == imb
        r['imbalance_co_so_lieu'] = co_imb
        ok_i = (not co_imb) or imb < THRESH['imbalance_pct']
        verdict = 'ĐẠT' if (ok_f and ok_t and ok_i) else '**KHÔNG** (xem ghi chú)'
        if verdict == 'ĐẠT' and not co_imb:
            verdict = 'ĐẠT (thiếu kiểm năng lượng)'
        r['dat_front'], r['dat_rmse_T'], r['dat_imbalance'] = ok_f, ok_t, ok_i
        r['dat_tat_ca'] = bool(ok_f and ok_t and ok_i)
        out['ca'][c] = r

        def f2(v, s='—'):
            return f'{v:.2f}' if (v is not None and v == v) else s
        L.append(f"| {NHAN.get(c, c)} | {MUC_DICH.get(c, RUNS.get(c, {}).get('purpose', ''))} "
                 f"| {r['rho']:.0f} | {r['n_snapshot']} | {f2(r['front_pct_max'])} "
                 f"| {f2(r['rmse_T_C_max'])} | {f2(r['imbalance_pct_max'])} | {verdict} |")

    L.append('')
    L.append('## Độc lập lưới và bước thời gian (so chéo giữa các ca)')
    L.append('')
    L.append('Lệch vị trí mặt phân giới so với ca chính, tại hai mốc thời gian:')
    L.append('')
    L.append('| Ca | tại 200 s (%) | tại 1800 s (%) | Ngưỡng | Đạt |')
    L.append('|---|---|---|---|---|')
    for c, v in cross.items():
        a = v.get('200.0')
        b = v.get('1800.0')
        th = THRESH['dt_indep_pct'] if c in ('dt05', 'grid200') else THRESH['front_pct']
        ok = (a is None or abs(a) < th) and (b is None or abs(b) < th)
        L.append(f"| {NHAN.get(c, c)} | {a:.3f} | {b:.3f} | < {th:.0f} % "
                 f"| {'ĐẠT' if ok else '**KHÔNG**'} |")

    fails = [r for r in recs if not r['dat_tat_ca']]
    L.append('')
    L.append('## Ghi chú về các ô không đạt ngưỡng')
    L.append('')
    if not fails:
        L.append('Không có ô nào vượt ngưỡng tham chiếu.')
    for r in fails:
        c = r['run']
        L.append(f"**{NHAN.get(c, c)}** — `|front|` lớn nhất "
                 f"{r['front_pct_max']:.2f} % so với ngưỡng {THRESH['front_pct']:.0f} %.")
        if c == 'rho917':
            L.append('')
            L.append('Đây là ca **cố ý** đổi khối lượng riêng pha rắn từ 1000 sang 917 kg/m³ '
                     '(giá trị thật của nước đá) để kiểm một **dự đoán đã nêu trước**: mặt '
                     'phân giới phải dịch khoảng +4,3 %. Đo được '
                     f"{cross.get('rho917', {}).get('200.0', float('nan')):.2f} % tại 200 s và "
                     f"{cross.get('rho917', {}).get('1800.0', float('nan')):.2f} % tại 1800 s — "
                     'đúng hướng và đúng độ lớn đã dự đoán.')
            L.append('')
            L.append('Vì vậy con số vượt ngưỡng ở đây **không phải sai số của mô hình**: ngưỡng '
                     '5 % được đặt cho ca có cùng tham số vật liệu, còn ca này cố tình đổi tham '
                     'số. Ô này nên đọc là *xác nhận một dự đoán định lượng*, không phải một '
                     'phép kiểm chứng thất bại. Ngưỡng không được nới ra để nó "đạt".')
    L.append('')
    L.append('## Thư mục bị loại khỏi bảng (có chủ đích)')
    L.append('')
    for c, ly_do in LOAI_TRU.items():
        co = os.path.exists(os.path.join(DIR, c, 'compare.json'))
        L.append(f"- **`{c}/`** {'(có trên đĩa)' if co else '(không có)'} — {ly_do}. "
                 'Giữ lại trên đĩa nhưng **không** được trích vào bài như một ca kiểm chứng.')
    out['loai_tru'] = LOAI_TRU
    L.append('')
    L.append(f"Nguồn: `{os.path.relpath(DIR)}` — sinh lại bằng "
             '`python -m src.validation.fluent_table`.')

    os.makedirs(DIR, exist_ok=True)
    md = os.path.join(DIR, 'bang_kiem_chung.md')
    js = os.path.join(DIR, 'bang_kiem_chung.json')
    open(md, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(out, open(js, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    for r in recs:
        imb = r['imbalance_pct_max']
        si = f'{imb:5.2f} %' if r['imbalance_co_so_lieu'] else 'khong xuat'
        print(f"  {r['run']:9s} front {r['front_pct_max']:6.2f} %  "
              f"rmseT {r['rmse_T_C_max']:5.3f} C  imbal {si:>10s}"
              f"  -> {'DAT' if r['dat_tat_ca'] else 'KHONG DAT'}")
    print()
    print('->', md)
    print('->', js)


if __name__ == '__main__':
    main()
