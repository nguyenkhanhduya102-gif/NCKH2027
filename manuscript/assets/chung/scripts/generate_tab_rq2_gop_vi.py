"""Bảng gộp RQ2 (Appendix E; docs/KHUNG_BAI_JES.md): vật lý vào học tăng cường ở đâu — v1, v2, v3 trong một bảng."""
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
         'v3_exp3': 'results/v3/exp3/v3_exp3_final.json', 'v3_3b': 'results/v3/offline/innovation_gate.json',
         'pphys': 'results/pphys_excess/pphys_excess.json'}
D = {k: json.loads((ROOT / p).read_text(encoding='utf-8')) for k, p in NGUON.items()}


def n(x, d=3, sign=True):
    s = f'{abs(x):.{d}f}'.replace('.', '{,}')
    if float(f'{x:.{d}f}') == 0:
        return f'${s}$'
    return f'$-{s}$' if x < 0 else (f'$+{s}$' if sign else f'${s}$')


def ci(c, d=2, sign=True):
    return f'\\newline\\mbox{{[{n(c[0], d, sign)}; {n(c[1], d, sign)}]}}'


def p_(x):
    if x is None:
        return '--'
    return n(x, 4, False) if x < 0.01 else n(x, 3, False)


def _p_greater(v):
    """p chinh xac mot phia H1: D > 0, liet ke du 2^n phep doi dau."""
    from itertools import product
    n, obs = len(v), sum(v) / len(v)
    return sum(sum(s * x for s, x in zip(d, v)) / n >= obs - 1e-15 for d in product((1, -1), repeat=n)) / 2 ** n


def _holm_v1_exp3(con):
    """Holm tren dung ho hai doi lap D_source, D_projection."""
    p = {k: _p_greater(con[k]['values']) for k in ('D_source', 'D_projection')}
    k1, k2 = sorted(p, key=p.get)
    a1 = min(1.0, 2 * p[k1])
    return {k1: a1, k2: max(a1, min(1.0, p[k2]))}


v1c = D['v1_exp2']['contrasts']
tost = D['v1_exp2']['cau_hoi_2_tost_phat_mem']
v1e3 = D['v1_exp3']['buoc4_kinh_te']['contrasts']
v1e4 = D['v1_exp4']['buoc4_R_soft']
V1E3_HOLM = _holm_v1_exp3(v1e3)
mt = D['main']['rows']
h2a = D['v2_exp2']['1_dich_vu']['ho_xac_nhan']
h2b = D['v2_exp3']['4_ho_H2b']
h2c = D['v2_exp4']['2_ho_R_soft_v2']
b1, b2 = D['v3_b1']['family'], D['v3_b2']['family']
e2 = D['v3_exp2']['family_E_O']
e3 = D['v3_exp3']['family']
g3b = D['v3_3b']
px = D['pphys']['methods']
px_rl = px['00 RL co so']['p_phys_excess_steps_proj']['mean']
px_pcrl = px['11 PCRL day du']['p_phys_excess_steps_proj']['mean']

MOC = [('v1 phạt mềm', v1c['phat_mem']['mean'], -0.423), ('v1 chiếu cứng', v1c['chieu_cung']['mean'], -1.349),
       ('v1 TOST', tost['p_tost'], 0.3755), ('v1 D_source p', v1e3['D_source']['p_holm'], 0.406),
       ('v1 R_soft load_110', v1e4['load_110']['mean'], 0.925), ('v2 S_proj p', h2a['S_proj']['p_holm'], 0.81),
       ('v2 G_pcrl', h2b['G_pcrl']['mean'], -0.031), ('v2 H2b p', h2b['G_pcrl']['p_holm'], 0.832),
       ('v2 R_soft load_110', h2c['load_110']['mean'], 1.682), ('v3 b1 dv', b1['delta_v_raw']['mean'], -3.743),
       ('v3 b2 dv', b2['delta_v_raw']['mean'], -3.556), ('v3 Exp2 v_raw', e2['v_raw']['mean'], -0.508),
       ('v3 Exp2 p', e2['v_raw']['p_holm'], 0.866), ('v3 Exp3 A_vraw', e3['A_vraw']['mean'], -0.538),
       ('v3 Exp3 p', e3['A_vraw']['p_holm'], 0.047), ('3b I1', g3b['I1']['AUC'], 0.313),
       ('RL thuần vượt P_phys', px_rl, 165.0), ('PCRL vượt P_phys sau chiếu', px_pcrl, 0.0)]
lech = [f'{k}: JSON {v:.4f} / ket_qua {r}' for k, v, r in MOC
        if round(v, len(str(r).split('.')[-1]) if '.' in str(r) else 0) != r]
print('Đối chiếu ket_qua.md:', 'khớp' if not lech else lech)

rows = [
    ('Hàm thưởng (v1)', 'Exp2, 20 seed', 'tiết kiệm, phạt mềm (điểm \\%)', f'{n(v1c["phat_mem"]["mean"])} {ci(v1c["phat_mem"]["ci95"])}$^{{t}}$',
     f'TOST\\newline {p_(tost["p_tost"])}', 'không giúp; chưa đủ bằng chứng tương đương'),
    ('', 'Exp3, 10 seed', 'AULC tiết kiệm, PCRL $-$ RL+LSTM', f'{n(v1e3["D_source"]["mean"])} {ci(v1e3["D_source"]["ci95"])}',
     p_(V1E3_HOLM['D_source']), 'không có bằng chứng học nhanh hơn'),
    ('', 'Exp4, 20 seed', '$R_{\\mathrm{soft}}$, tải $\\times1{,}1$', f'{n(v1e4["load_110"]["mean"])} {ci(v1e4["load_110"]["ci95"])}',
     p_(v1e4['load_110']['p_holm']), 'không bền hơn (Holm $p = 1$ ở cả ba kịch bản)'),
    ('Tích hợp vào actor--critic (v2)', 'H2a, 20 seed', 'dịch vụ $S_{\\mathrm{proj}}$', f'{n(h2a["S_proj"]["mean"])} {ci(h2a["S_proj"]["ci95"])}',
     p_(h2a['S_proj']['p_holm']), 'không ủng hộ'),
    ('', 'H2b, 10 seed', 'AULC tiết kiệm $G_{\\mathrm{pcrl}}$ (v2 $-$ v1)', f'{n(h2b["G_pcrl"]["mean"])} {ci(h2b["G_pcrl"]["ci95"])}',
     p_(h2b['G_pcrl']['p_holm']), 'không ủng hộ'),
    ('', 'H2c, 20 seed', '$R_{\\mathrm{soft}}$, tải $\\times1{,}1$', f'{n(h2c["load_110"]["mean"])} {ci(h2c["load_110"]["ci95"])}',
     p_(h2c['load_110']['p_holm']), 'không ủng hộ'),
    ('Quan sát (v3)', 'Bước 1, O2 oracle, 20 seed', '$\\Delta v_{\\mathrm{raw}}$', f'{n(b1["delta_v_raw"]["mean"])} {ci(b1["delta_v_raw"]["ci95"])}',
     p_(b1['delta_v_raw']['p_holm']), 'giúp (cận trên)'),
    ('', 'Bước 2, O1a oracle, 20 seed', '$\\Delta v_{\\mathrm{raw}}$', f'{n(b2["delta_v_raw"]["mean"])} {ci(b2["delta_v_raw"]["ci95"])}',
     p_(b2['delta_v_raw']['p_holm']), 'giúp (đặc trưng đo được, không nhiễu)'),
    ('', 'Exp2, O1b cảm biến, 20 seed', '$E_O(v_{\\mathrm{raw}})$', f'{n(e2["v_raw"]["mean"])} {ci(e2["v_raw"]["ci95"])}',
     p_(e2['v_raw']['p_holm']), 'chưa đủ bằng chứng về khác biệt'),
    ('', 'Exp3, O1b cảm biến, 10 seed', 'AULC $v_{\\mathrm{raw}}$', f'{n(e3["A_vraw"]["mean"])} {ci(e3["A_vraw"]["ci95"])}',
     p_(e3['A_vraw']['p_holm']), 'thấp hơn, chủ yếu ở 100k bước (sát ngưỡng)'),
    ('Lớp an toàn B1 (v3)', 'Cổng 3b', 'AUC phần dư đổi mới, có mặt pha', f'{n(g3b["I1"]["AUC"], 3, False)} {ci(g3b["I1"]["ci95"], 3, False)}',
     '--', 'không đạt cổng ($\\ge 0{,}70$): dừng, không kiểm tra tiếp'),
    ('Lan can chiếu cứng (v1)', 'Exp2, 20 seed', 'tiết kiệm, chiếu cứng (điểm \\%)', f'{n(v1c["chieu_cung"]["mean"])} {ci(v1c["chieu_cung"]["ci95"])}$^{{t}}$',
     '--', 'vi phạm trần truyền nhiệt '
     f'{n(px_rl, 1, False)} $\\to$ {n(px_pcrl, 0, False)} bước/ngày, giảm SoC ngoài dải, đổi lại mất tiết kiệm'),
]
L = ['% SINH TỰ ĐỘNG bởi manuscript/assets/chung/scripts/generate_tab_rq2_gop_vi.py — không sửa tay.',
     '\\begin{table}[htbp]', '\\centering',
     '\\caption{Vật lý vào học tăng cường ở đâu (RQ2): kết quả của các họ kiểm định đã khóa trước dữ liệu ở v1, v2, v3. Hiệu ứng là trung bình hiệu ghép '
     'cặp theo seed, kèm CI95 bootstrap trong ngoặc vuông; dấu $^{t}$ chỉ CI95 theo phân phối Student $t$. $p_{\\mathrm{Holm}}$ là $p$ của kiểm định đổi dấu chính xác '
     'hai phía (một phía ở Exp3, Exp4 của v1 và H2c, theo giao thức khóa trước), hiệu chỉnh Holm trong từng họ; riêng hàng phạt mềm ở v1 Exp2 dùng TOST \\cite{schuirmann1987tost} với biên $\\pm0{,}5$ điểm \\%. Đại lượng $v_{\\mathrm{raw}}$ (lệnh thô ra ngoài miền khả thi thật) và thiếu lạnh: âm là tốt hơn; tiết kiệm: '
     'dương là tốt hơn.}',
     '\\label{tab:rq2-gop}', '\\scriptsize\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{@{}' + ''.join(f'>{{\\raggedright\\arraybackslash}}p{{{w}\\textwidth}}' for w in (0.16, 0.14, 0.18, 0.16, 0.08, 0.22))
     + '@{}}',
     '\\toprule', 'Vị trí đặt vật lý & Thí nghiệm & Đại lượng & Hiệu ứng [CI95] & $p_{\\mathrm{Holm}}$ & Kết luận \\\\', '\\midrule']
for i, r in enumerate(rows):
    if r[0] and i:
        L.append('\\addlinespace[2pt]')
    L.append(' & '.join(r) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}',
      '\\par\\smallskip\\footnotesize H2a--H2c: giả thuyết của v2 về dịch vụ, hiệu quả học và độ bền. '
      '$S_{\\mathrm{proj}}$: hiệu ứng chính của chiếu cứng lên thiếu lạnh trong thí nghiệm $2\\times2$ của v2; '
      '$G_{\\mathrm{pcrl}}$: AULC tiết kiệm của PCRL ở v2 trừ v1; '
      '$R_{\\mathrm{soft}}$: thay đổi hiệu ứng của phạt mềm lên thiếu lạnh khi chuyển từ điều kiện danh định sang kịch bản lệch; '
      '$E_O$: hiệu ghép cặp O1bB0 $-$ O0B0. Hàng Exp3 của v1: $p$ tính lại theo hướng đã khóa (\\cref{tab:hau-nghiem}).',
      '\\end{table}']
TEX = PART / 'tables' / 'tab_rq2_gop_vi.tex'
TEX.parent.mkdir(parents=True, exist_ok=True)
TEX.write_text('\n'.join(L) + '\n', encoding='utf-8')
prov = {'bang': 'manuscript/assets/chung/tables/tab_rq2_gop_vi.tex', 'script': 'manuscript/assets/chung/scripts/generate_tab_rq2_gop_vi.py',
        'sinh_luc': datetime.now().isoformat(timespec='seconds'),
        'nguon': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in NGUON.values()},
        'doi_chieu': lech or 'khớp ket_qua.md mục 2–4',
        'ghi_chu': 'Hàng chiếu cứng: lệnh vượt trần truyền nhiệt P_phys sau chiếu (pphys_excess.json, p_phys_excess_steps_proj): RL thuần 165,0 -> PCRL 0. '
                   'Bản trước dùng nhầm tes_violations (180 -> 0), là lệnh đi ngược BIÊN SoC (pcm_env.py); sửa 03/11/2026.'}
(PART / 'provenance' / 'tab_rq2_gop_vi.json').write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding='utf-8')
print('Viết', TEX.relative_to(ROOT))
