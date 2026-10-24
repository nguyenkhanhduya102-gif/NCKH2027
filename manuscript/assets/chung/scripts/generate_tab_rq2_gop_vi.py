"""Bảng gộp RQ2 (Appendix E;: vật lý vào học tăng cường ở đâu — v1, v2, v3 trong một bảng."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
PART = Path(__file__).resolve().parents[1]
ROOT = PART.parents[2]
NGUON = {'v1_exp2': 'results/exp2_ablation/exp2_final.json', 'v1_exp3': 'results/exp3_data_efficiency/exp3_final.json',
         'v1_exp4': 'results/exp4_robustness/exp4_final.json', 'main': 'results/main_table/main_table.json',
         'v2_exp2': 'results/v2/exp2_ablation/exp2_v2_final.json', 'v2_exp3': 'results/v2/exp3_data_efficiency/exp3_v2_final.json',
         'v2_exp4': 'results/v2/exp4_robustness/exp4_v2_final.json', 'v3_b1': 'results/v3/oracle/v3_oracle_final.json',
         'v3_b2': 'results/v3/o1_oracle/v3_o1_final.json', 'v3_exp2': 'results/v3/exp2/v3_exp2_final.json',
         'v3_exp3': 'results/v3/exp3/v3_exp3_final.json', 'v3_3b': 'results/v3/offline/innovation_gate.json'}
D = {k: json.loads((ROOT / p).read_text(encoding='utf-8')) for k, p in NGUON.items()}


def n(x, d=3, sign=True):
    s = f'{abs(x):.{d}f}'.replace('.', '{,}')
    if float(f'{x:.{d}f}') == 0:
        return f'${s}$'
    return f'$-{s}$' if x < 0 else (f'$+{s}$' if sign else f'${s}$')


def ci(c, d=2, sign=True):
    return f'[{n(c[0], d, sign)}; {n(c[1], d, sign)}]'


def p_(x):
    if x is None:
        return '--'
    return n(x, 4, False) if x < 0.01 else n(x, 3, False)


v1c = D['v1_exp2']['contrasts']
tost = D['v1_exp2']['cau_hoi_2_tost_phat_mem']
v1e3 = D['v1_exp3']['buoc4_kinh_te']['contrasts']
v1e4 = D['v1_exp4']['buoc4_R_soft']
mt = D['main']['rows']
h2a = D['v2_exp2']['1_dich_vu']['ho_xac_nhan']
h2b = D['v2_exp3']['4_ho_H2b']
h2c = D['v2_exp4']['2_ho_R_soft_v2']
b1, b2 = D['v3_b1']['family'], D['v3_b2']['family']
e2 = D['v3_exp2']['family_E_O']
e3 = D['v3_exp3']['family']
g3b = D['v3_3b']

MOC = [('v1 phạt mềm', v1c['phat_mem']['mean'], -0.423), ('v1 chiếu cứng', v1c['chieu_cung']['mean'], -1.349),
       ('v1 TOST', tost['p_tost'], 0.3755), ('v1 D_source p', v1e3['D_source']['p_holm'], 0.406),
       ('v1 R_soft load_110', v1e4['load_110']['mean'], 0.925), ('v2 S_proj p', h2a['S_proj']['p_holm'], 0.81),
       ('v2 G_pcrl', h2b['G_pcrl']['mean'], -0.031), ('v2 H2b p', h2b['G_pcrl']['p_holm'], 0.832),
       ('v2 R_soft load_110', h2c['load_110']['mean'], 1.682), ('v3 b1 dv', b1['delta_v_raw']['mean'], -3.743),
       ('v3 b2 dv', b2['delta_v_raw']['mean'], -3.556), ('v3 Exp2 v_raw', e2['v_raw']['mean'], -0.508),
       ('v3 Exp2 p', e2['v_raw']['p_holm'], 0.866), ('v3 Exp3 A_vraw', e3['A_vraw']['mean'], -0.538),
       ('v3 Exp3 p', e3['A_vraw']['p_holm'], 0.047), ('3b I1', g3b['I1']['AUC'], 0.313),
       ('RL thuần tes', mt['PureRL']['tes_violations']['mean'], 180.0), ('PCRL tes', mt['PCRL']['tes_violations']['mean'], 0.0)]
lech = [f'{k}: JSON {v:.4f} / ket_qua {r}' for k, v, r in MOC
        if round(v, len(str(r).split('.')[-1]) if '.' in str(r) else 0) != r]
print('Đối chiếu ket_qua.md:', 'khớp' if not lech else lech)

rows = [
    ('\\ding{172} Hàm thưởng (v1)', 'Exp2, 20 seed', 'tiết kiệm, phạt mềm (điểm \\%)', f'{n(v1c["phat_mem"]["mean"])} {ci(v1c["phat_mem"]["ci95"])}$^{{t}}$',
     f'TOST {p_(tost["p_tost"])}', 'không giúp; chưa đủ bằng chứng tương đương'),
    ('', 'Exp3, 10 seed', 'AULC tiết kiệm, PCRL $-$ thay thế', f'{n(v1e3["D_source"]["mean"])} {ci(v1e3["D_source"]["ci95"])}',
     p_(v1e3['D_source']['p_holm']), 'không có bằng chứng học nhanh hơn'),
    ('', 'Exp4, 20 seed', '$R_{\\mathrm{soft}}$, tải $\\times1{,}1$', f'{n(v1e4["load_110"]["mean"])} {ci(v1e4["load_110"]["ci95"])}',
     p_(v1e4['load_110']['p_holm']), 'không bền hơn (Holm $p = 1$ ở cả ba kịch bản)'),
    ('\\ding{173} Tích hợp vào actor--critic (v2)', 'H2a, 20 seed', 'dịch vụ $S_{\\mathrm{proj}}$', f'{n(h2a["S_proj"]["mean"])} {ci(h2a["S_proj"]["ci95"])}',
     p_(h2a['S_proj']['p_holm']), 'không ủng hộ'),
    ('', 'H2b, 10 seed', 'AULC tiết kiệm $G_{\\mathrm{pcrl}}$ (v2 $-$ v1)', f'{n(h2b["G_pcrl"]["mean"])} {ci(h2b["G_pcrl"]["ci95"])}',
     p_(h2b['G_pcrl']['p_holm']), 'không ủng hộ'),
    ('', 'H2c, 20 seed', '$R_{\\mathrm{soft}}$, tải $\\times1{,}1$', f'{n(h2c["load_110"]["mean"])} {ci(h2c["load_110"]["ci95"])}',
     p_(h2c['load_110']['p_holm']), 'không ủng hộ'),
    ('\\ding{175} Quan sát (v3)', 'Bước 1, O2 oracle, 20 seed', '$\\Delta v_{\\mathrm{raw}}$', f'{n(b1["delta_v_raw"]["mean"])} {ci(b1["delta_v_raw"]["ci95"])}',
     p_(b1['delta_v_raw']['p_holm']), 'giúp (cận trên)'),
    ('', 'Bước 2, O1a oracle, 20 seed', '$\\Delta v_{\\mathrm{raw}}$', f'{n(b2["delta_v_raw"]["mean"])} {ci(b2["delta_v_raw"]["ci95"])}',
     p_(b2['delta_v_raw']['p_holm']), 'giúp (đặc trưng đo được, không nhiễu)'),
    ('', 'Exp2, O1b cảm biến, 20 seed', '$E_O(v_{\\mathrm{raw}})$', f'{n(e2["v_raw"]["mean"])} {ci(e2["v_raw"]["ci95"])}',
     p_(e2['v_raw']['p_holm']), 'chưa đủ bằng chứng về khác biệt'),
    ('', 'Exp3, O1b cảm biến, 10 seed', 'AULC $v_{\\mathrm{raw}}$', f'{n(e3["A_vraw"]["mean"])} {ci(e3["A_vraw"]["ci95"])}',
     p_(e3['A_vraw']['p_holm']), 'học hành vi khả thi nhanh hơn (sát ngưỡng)'),
    ('\\ding{174} Lan can theo bất định (v3)', 'Cổng 3b', 'AUC innovation, có mặt pha', f'{n(g3b["I1"]["AUC"], 3, False)} {ci(g3b["I1"]["ci95"], 3, False)}',
     '--', 'không đạt cổng ($\\ge 0{,}70$): dừng, không kiểm tiếp'),
    ('Lan can chiếu cứng (v1)', 'Exp2, 20 seed', 'tiết kiệm, chiếu cứng (điểm \\%)', f'{n(v1c["chieu_cung"]["mean"])} {ci(v1c["chieu_cung"]["ci95"])}$^{{t}}$',
     '--', 'cần thiết, có giá: vi phạm trần truyền nhiệt '
     f'{n(mt["PureRL"]["tes_violations"]["mean"], 1, False)} $\\to$ {n(mt["PCRL"]["tes_violations"]["mean"], 0, False)} bước/ngày'),
]
L = ['% SINH TỰ ĐỘNG bởi manuscript/assets/chung/scripts/generate_tab_rq2_gop_vi.py — không sửa tay. Cần gói pifont (\\ding).',
     '\\begin{table}[htbp]', '\\centering',
     '\\caption{Vật lý vào học tăng cường ở đâu (RQ2): kết quả của các họ kiểm đã khóa trước dữ liệu ở v1, v2, v3. Hiệu ứng là trung bình ghép '
     'cặp theo seed [CI95 bootstrap; $^{t}$: CI95 Student $t$]; $p$ sign-flip chính xác hai phía, hiệu chỉnh Holm trong từng họ (v1 Exp2: TOST với '
     'biên $\\pm0{,}5$ điểm \\%). Đại lượng $v_{\\mathrm{raw}}$ (lệnh thô ra ngoài miền khả thi thật) và thiếu lạnh: âm là tốt hơn; tiết kiệm: '
     'dương là tốt hơn. Kết luận ghi theo câu chữ của giao thức; “không ủng hộ” và “chưa đủ bằng chứng” không có nghĩa là không có hiệu ứng.}',
     '\\label{tab:rq2-gop}', '\\scriptsize\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{@{}p{0.17\\textwidth}p{0.15\\textwidth}p{0.18\\textwidth}p{0.17\\textwidth}p{0.06\\textwidth}p{0.21\\textwidth}@{}}',
     '\\toprule', 'Vị trí đặt vật lý & Thí nghiệm & Đại lượng & Hiệu ứng [CI95] & $p_{\\mathrm{Holm}}$ & Kết luận \\\\', '\\midrule']
for i, r in enumerate(rows):
    if r[0] and i:
        L.append('\\addlinespace[2pt]')
    L.append(' & '.join(r) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
TEX = PART / 'tables' / 'tab_rq2_gop_vi.tex'
TEX.parent.mkdir(parents=True, exist_ok=True)
TEX.write_text('\n'.join(L) + '\n', encoding='utf-8')
prov = {'bang': 'manuscript/assets/chung/tables/tab_rq2_gop_vi.tex', 'script': 'manuscript/assets/chung/scripts/generate_tab_rq2_gop_vi.py',
        'sinh_luc': datetime.now().isoformat(timespec='seconds'),
        'nguon': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in NGUON.values()},
        'doi_chieu': lech or 'khớp ket_qua.md mục 2–4',
        'ghi_chu': 'tes_violations (180 → 0) là vi phạm trần truyền nhiệt (bước/ngày); ket_qua.md dòng 20 và mục 1.4 ghi "vi phạm biên SoC" — lệch tên'}
(PART / 'provenance' / 'tab_rq2_gop_vi.json').write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding='utf-8')
print('Viết', TEX.relative_to(ROOT))

if '--no-pdf' not in sys.argv:
    sys.path.insert(0, str(ROOT / 'manuscript/assets/scripts'))
    import build_tables_pdf as B
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(ROOT / 'manuscript/values.tex', tmp / 'values.tex')
        pre = (ROOT / 'manuscript/preamble.tex').read_text(encoding='utf-8')
        for k, v in B.FONT_FILES.items():
            pre = pre.replace(k, v)
        (tmp / 'preamble.tex').write_text(pre + '\n\\usepackage{pifont}\n', encoding='utf-8')
        shutil.copy(TEX, tmp / TEX.name)
        (tmp / 'doc.tex').write_text(B.WRAP.replace('TABLE', TEX.stem), encoding='utf-8')
        r = subprocess.run([r'C:\Users\nguye\tools\tectonic\tectonic.exe', 'doc.tex'], cwd=tmp, capture_output=True, text=True,
                           encoding='utf-8', errors='replace')
        if r.returncode == 0:
            (PART / 'tables' / 'pdf').mkdir(exist_ok=True)
            shutil.copy(tmp / 'doc.pdf', PART / 'tables' / 'pdf' / f'{TEX.stem}.pdf')
            print('PDF xem nhanh: chung/tables/pdf/' + TEX.stem + '.pdf')
        else:
            print(r.stderr[-1500:])
