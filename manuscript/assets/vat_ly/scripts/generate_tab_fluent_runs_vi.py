"""Bảng B1 — năm run Fluent: độc lập bước thời gian, lưới, A_mush và kiểm dự đoán mật độ."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / 'results' / 'validation_fluent'
OUT = Path(__file__).with_name('tab_fluent_runs_vi.tex')
PROV = Path(__file__).with_name('tab_fluent_runs_vi_provenance.json')
RUNS = [
    ('main', 'cấu hình chính', 0.25, '100 × 8', 1e6, 1000),
    ('dt05', 'bước thời gian ×2', 0.5, '100 × 8', 1e6, 1000),
    ('grid200', 'lưới ×2 theo $x$', 0.25, '200 × 8', 1e6, 1000),
    ('mush5', '$A_{\\mathrm{mush}}$ ÷10', 0.25, '100 × 8', 1e5, 1000),
    ('rho917', 'mật độ đá 917', 0.25, '100 × 8', 1e6, 917),
]


def vn(x, nd):
    return f'{x:.{nd}f}'.replace('.', '{,}')


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    scen = load(SRC / 'scenario.json')['runs']
    cross = load(SRC / 'cross_runs.json')
    rows, prov = [], {}
    for run, change, dt, mesh, amush, rho in RUNS:
        d = load(SRC / run / 'compare.json')
        if run in scen:
            s = scen[run]
            assert math.isclose(s['dt'], dt) and math.isclose(s['a_mush'], amush) and \
                math.isclose(s['rho'], rho), run
        assert math.isclose(d['rho'], rho), run
        r = d['rows']
        front = max(abs(x['front_err_pct']) for x in r)
        rmse = max(x['rmse_T_C'] for x in r)
        imb = [x['imbalance_pct'] for x in r if x['imbalance_pct'] == x['imbalance_pct']]
        imb_max = max(imb) if imb else float('nan')
        c = cross.get(run)
        rows.append(dict(run=run, change=change, dt=dt, mesh=mesh, amush=amush, rho=rho,
                         n_marks=len(r), front_max_pct=front, rmse_max_C=rmse,
                         imbalance_max_pct=imb_max,
                         vs_main_200=None if c is None else c['200.0'],
                         vs_main_1800=None if c is None else c['1800.0']))
        prov[run] = hashlib.sha256((SRC / run / 'compare.json').read_bytes()).hexdigest()

    th = load(SRC / 'main' / 'compare.json')['thresholds']
    L = [r'\begin{table}[htbp]', r'\centering',
         r'\caption{Năm ca chạy Fluent dùng để kiểm chứng twin enthalpy 1D (100 nút, bước 0,25~s). '
         r'Sai số so với twin lấy giá trị lớn nhất trên 12 mốc từ 25 đến 1800~s (\texttt{dt05}: 10 mốc từ 50~s);cột cuối là độ '
         r'lệch vị trí mặt pha của ca chạy so với ca chính tại 200~s / 1800~s. '
         f'Ngưỡng nghiệm thu: mặt pha $\\leq{vn(th["front_pct"], 0)}\\%$, RMSE nhiệt độ '
         f'$\\leq{vn(th["rmse_T_C"], 0)}$~°C, mất cân bằng năng lượng $\\leq{vn(th["imbalance_pct"], 0)}\\%$, '
         f'độc lập bước thời gian $<{vn(th["dt_indep_pct"], 0)}\\%$.}}',
         r'\label{tab:fluent-runs}', r'\small\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
         r'Ca chạy & Thay đổi & \shortstack{$\Delta t$\\(s)} & Lưới & \shortstack{Mặt pha\\(\%)} & '
         r'\shortstack{RMSE $T$\\(°C)} & \shortstack{Mất cân\\bằng (\%)} & \shortstack{So với\\chính (\%)} \\', r'\midrule']
    for x in rows:
        imb = '--' if x['imbalance_max_pct'] != x['imbalance_max_pct'] else vn(x['imbalance_max_pct'], 3)
        vs = '--' if x['vs_main_200'] is None else \
            f"{vn(x['vs_main_200'], 2)} / {vn(x['vs_main_1800'], 2)}"
        L.append(f"\\texttt{{{x['run']}}} & {x['change']} & {vn(x['dt'], 2)} & {x['mesh']} & "
                 f"{vn(x['front_max_pct'], 3)} & {vn(x['rmse_max_C'], 3)} & {imb} & {vs} \\\\")
    L += [r'\bottomrule', r'\end{tabular}',
          r'\par\smallskip\footnotesize Ca chạy \texttt{grid200} không xuất tích phân nhiệt qua '
          r'tường nên không tính mất cân bằng năng lượng. Fluent chỉ khai một $\rho$ cho cả hai pha; '
          r'ca chính dùng 1000~kg/m$^3$ để khớp nhiệt ẩn thể tích $\rho_lL$ của twin (twin chỉ dùng '
          r'$\rho_s = 917$ cho nhiệt hiện của đá). Ca chạy \texttt{rho917} đổi $\rho$ chung này sang 917 '
          r'để kiểm tra dự đoán định lượng: mặt pha của Fluent dịch $+4{,}5$--$4{,}8\%$ so với ca chính, '
          r'đúng chiều và độ lớn dự kiến; sai số so với twin ở ca chạy này phản ánh khác biệt tham số '
          r'có chủ ý, không phải sai số mô hình. Sai số mặt pha lớn nhất của \texttt{grid200} (3,84\%) '
          r'rơi vào mốc 25~s khi lớp đá mới dày 1,2~mm (lệch 0,046~mm); từ 600~s trở đi sai số dưới 0,3\%.',
          r'\end{table}']
    OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
    PROV.write_text(json.dumps({'rows': rows, 'thresholds': th, 'source_sha256': prov,
                                'excluded': {'noisy': 'bộ dữ liệu giả thử pipeline (_pseudo)'}},
                               ensure_ascii=False, indent=2), encoding='utf-8')
    for x in rows:
        print(f"{x['run']:8s} front {x['front_max_pct']:.3f}%  rmse {x['rmse_max_C']:.3f}  "
              f"imb {x['imbalance_max_pct']:.3f}  vs main {x['vs_main_200']} / {x['vs_main_1800']}")
    print(OUT)


if __name__ == '__main__':
    main()
