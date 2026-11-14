"""Hình Exp3 v3 (bản nháp): đường cong học v_raw và u theo ngân sách, O0B0 và O1bB0 (cả hai qua cảm biến + UKF),"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np
from scipy.stats import t as student
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_common as C

LANG = 'vi'
if '--lang' in sys.argv:
    i = sys.argv.index('--lang')
    LANG = sys.argv[i + 1]
    del sys.argv[i:i + 2]
SCRIPT = 'manuscript/assets/v3/scripts/generate_v3_fig_exp3.py'
NAME = f'fig_v3_exp3_{LANG}'
FINAL = 'results/v3/exp3/v3_exp3_final.json'
FINAL_V1 = 'results/exp3_data_efficiency/exp3_final.json'
REC3 = 'results/v3/exp3/records/{c}_b{b}_seed{s}.json'
REC2 = 'results/v3/exp2/records/{c}_seed{s}.json'
REUSE = 'results/v3/exp3/records/{c}_reuse200k_seed0.json'
CELLS = ('O0B0', 'O1B0')
SEEDS = list(range(10))
SVC_TOL, FEAS_TOL = 0.5, 0.5

F = C.load(FINAL)
V1 = C.load(FINAL_V1)['buoc4_kinh_te']['contrasts']
B = F['budgets']
assert B == [12500, 25000, 50000, 100000, 200000]

paths, recs = [], {}
for c in CELLS:
    for s in SEEDS:
        for b in B:
            p = REC3.format(c=c, b=b, s=s) if b < 200000 else REC2.format(c=c, s=s)
            r = C.load(p)
            assert not r['src_dirty'] and r['pcrl_version'] == 'v3'
            assert b == 200000 or r['timesteps'] == b
            recs[(c, b, s)] = r
            paths.append(p)
    rr = C.load(REUSE.format(c=c))
    assert rr.get('trung_exp2') is True, 'phép kiểm dùng lại 200k không đạt'
    paths.append(REUSE.format(c=c))
assert len({r['protocol_fp'] for r in recs.values()}) == 1
GIT_REC = sorted({r['git_hash'] for r in recs.values()})


def grid(c, m):
    """[seed, ngân sách] trung bình 28 ngày."""
    return np.array([[np.mean([d[m] for d in recs[(c, b, s)]['per_day']]) for b in B] for s in SEEDS])


MET = ('v_raw', 'unmet_kWh', 'p_phys_excess_kWh_tol')
D = {c: {m: grid(c, m) for m in MET} for c in CELLS}
for c in CELLS:
    for m in MET:
        np.testing.assert_allclose(D[c][m].mean(0), F['duong_cong_trung_binh'][c][m], rtol=1e-12, atol=1e-15)

X = np.log2(B)


def aulc(y):
    return float(np.trapezoid(y, X) / (X[-1] - X[0]))


for k, m in (('A_vraw', 'v_raw'), ('A_u', 'unmet_kWh')):
    diff = [aulc(D['O1B0'][m][i]) - aulc(D['O0B0'][m][i]) for i in range(len(SEEDS))]
    np.testing.assert_allclose(diff, F['family'][k]['values'], atol=1e-12)


def first_ok(c):
    u, p = D[c]['unmet_kWh'].mean(0), D[c]['p_phys_excess_kWh_tol'].mean(0)
    return next((b for b, a, q in zip(B, u, p) if a <= SVC_TOL and q <= FEAS_TOL), None)


REACH = {c: first_ok(c) for c in CELLS}
assert REACH == F['dat_som_nhat']

fa, fu = F['family']['A_vraw'], F['family']['A_u']
lech = []
got = (round(fa['mean'], 2), round(fa['ci95'][0], 2), round(fa['ci95'][1], 2), round(fa['p_holm'], 3), round(fa['dz'], 2))
if got != (-0.54, -0.94, -0.17, 0.047, -0.83):
    lech.append(f'A_vraw {got}')
got = (round(fu['mean'], 3), round(fu['ci95'][0], 3), round(fu['ci95'][1], 3), round(fu['p_holm'], 3))
if got != (-0.129, -0.364, 0.122, 0.340):
    lech.append(f'A_u {got}')
if C.dem_dau(fa['values'])[0] != 8 or C.dem_dau(fu['values'])[0] != 6:
    lech.append(f'seed giảm A_vraw/A_u {C.dem_dau(fa["values"])}/{C.dem_dau(fu["values"])} khác 8/10, 6/10')
u12 = D['O1B0']['unmet_kWh'][:, 0].mean()
if round(u12, 3) != 0.494:
    lech.append(f'u O1b 12,5k = {u12:.3f} khác 0,494')
for k, ref in (('D_source', (-0.082, 0.406)), ('D_projection', (-0.163, 0.406))):
    if (round(V1[k]['mean'], 3), round(V1[k]['p_holm'], 3)) != ref:
        lech.append(f'v1 {k}')
print('Đối chiếu ket_qua.md / NHAT_KY 143b:', 'khớp' if not lech else lech)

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


_h = _holm_v1_exp3(V1)
V1 = {k: ({**v, 'p_holm': _h[k]} if k in _h else v) for k, v in V1.items()}

INK, MUTED, GRID = '#222222', '#666666', '#E6E6E6'
COL = {'O0B0': '#D55E00', 'O1B0': '#0072B2'}
MK = {'O0B0': 'o', 'O1B0': 's'}
LS = {'O0B0': '--', 'O1B0': '-'}
EN = LANG == 'en'


def L(vi, en):
    return en if EN else vi


def vn(x, d=2):
    return f'{x:.{d}f}'.replace('-', '−') if EN else C.vn(x, d)


LAB = L({'O0B0': 'O0 (quan sát gốc)', 'O1B0': 'O1b (+ vùng trao đổi nhiệt)'},
        {'O0B0': 'O0 (baseline observation)', 'O1B0': 'O1b (+ heat-exchanger zone)'})
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
comma = matplotlib.ticker.FuncFormatter(lambda v, _: (f'{v:g}' if EN else f'{v:g}'.replace('.', ',')).replace('-', '−'))
XT = [L('12,5k', '12.5k'), '25k', '50k', '100k', '200k*']
OFF = {'O0B0': -0.04, 'O1B0': 0.04}


def tci(m):
    mu = m.mean(0)
    h = student.ppf(.975, m.shape[0] - 1) * m.std(0, ddof=1) / np.sqrt(m.shape[0])
    return mu, mu - h, mu + h


def curve(ax, m):
    for c in CELLS:
        mu, lo, hi = tci(D[c][m])
        for e in (np.maximum(lo, 0), hi):
            ax.plot(X, e, color=COL[c], lw=0.7, ls=LS[c], alpha=0.55)
        ax.plot(X + OFF[c], mu, ls=LS[c], color=COL[c], lw=1.4, marker=MK[c], ms=4, mfc=COL[c],
                mec='white', mew=0.6, zorder=3, label=LAB[c])
    ax.set_xticks(X, XT)
    ax.set_xlabel(L('Ngân sách học (bước, thang log₂)', 'Training budget (steps, log₂ scale)'))
    ax.yaxis.set_major_formatter(comma)


def fmt_ci(f, d=2):
    return f'{vn(f["mean"], d)} [{vn(f["ci95"][0], d)}; {vn(f["ci95"][1], d)}]'


fig = plt.figure(figsize=(180 / 25.4, 86 / 25.4))
gs = GridSpec(4, 3, figure=fig, width_ratios=[1, 1, 1.12], hspace=1.55, wspace=0.36,
              left=0.065, right=0.985, top=0.885, bottom=0.27)
axA, axB = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])

curve(axA, 'v_raw')
axA.set_ylabel(L('$v_{\\mathrm{raw}}$ (đ.v.·h/ngày)', '$v_{\\mathrm{raw}}$ (p.u.·h/day)'))
axA.set_ylim(0, 5.6)

curve(axB, 'unmet_kWh')
axB.axhline(SVC_TOL, color=MUTED, lw=0.7, ls=':', zorder=1)
axB.set_ylabel(L('Thiếu lạnh $u$ (kWh/ngày)', 'Unmet cooling $u$ (kWh/day)'))
axB.set_ylim(0, 1.62)
axB.set_xlim(X[0] - 0.3, X[-1] + 0.3)
for c in CELLS:
    i = B.index(REACH[c])
    y = D[c]['unmet_kWh'][:, i].mean()
    axB.plot(X[i] + OFF[c], y, ls='', marker='o', ms=10, mfc='none', mec=COL[c], mew=0.9, zorder=4)
axA.set_xlim(X[0] - 0.3, X[-1] + 0.3)

ROWS = [('v1', 'D_source', V1['D_source'], 'v1: PCRL − RL+LSTM',
         L('AULC tiết kiệm (điểm %)', 'AULC savings (pp)')),
        ('v1', 'D_projection', V1['D_projection'], L('v1: PCRL − phạt mềm', 'v1: PCRL − soft penalty'),
         L('AULC tiết kiệm (điểm %)', 'AULC savings (pp)')),
        ('v3', 'A_vraw', fa, 'v3: O1b − O0', L('AULC $v_{\\mathrm{raw}}$ (đ.v.·h/ngày)', 'AULC $v_{\\mathrm{raw}}$ (p.u.·h/day)')),
        ('v3', 'A_u', fu, 'v3: O1b − O0', L('AULC $u$ (kWh/ngày)', 'AULC $u$ (kWh/day)'))]
rng = np.random.default_rng(0)
for i, (ver, key, f, title, unit) in enumerate(ROWS):
    ax = fig.add_subplot(gs[i, 2])
    vals = np.asarray(f['values'])
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.scatter(vals, rng.uniform(-0.25, 0.25, len(vals)), s=7, color='#9A9A9A', lw=0, zorder=2)
    lo, hi = f['ci95']
    sig = f['p_holm'] < 0.05
    ax.errorbar(f['mean'], 0, xerr=[[f['mean'] - lo], [hi - f['mean']]], fmt='D', ms=4, capsize=2,
                color=INK, mfc=INK if sig else 'white', lw=1.0, zorder=3)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 0.6)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.xaxis.set_major_formatter(comma)
    ax.tick_params(axis='x', length=2, pad=1)
    if unit:
        ax.set_xlabel(unit, fontsize=7, labelpad=1)
    ax.set_title(title, fontsize=7, loc='left', pad=2)
    ax.text(1.0, 1.0, f'$p_{{\\mathrm{{Holm}}}}$ = {vn(f["p_holm"], 3)}', transform=ax.transAxes, ha='right',
            va='bottom', fontsize=7, fontweight='bold' if sig else 'normal')
    m = max(abs(vals).max(), abs(lo), abs(hi)) * 1.1
    ax.set_xlim(-m, m)

for ax, lab in ((axA, L('(a) Khả thi', '(a) Feasibility')), (axB, L('(b) Dịch vụ', '(b) Service'))):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(lab, loc='left', fontsize=8, fontweight='bold', pad=4)
fig.text(0.625, 0.965, L('(c) Hiệu AULC ghép cặp', '(c) Paired AULC differences'), fontsize=8, fontweight='bold', ha='left')
h, l = axA.get_legend_handles_labels()
h += [plt.Line2D([], [], color=MUTED, lw=0.7, alpha=0.8, label=L('biên CI95 theo seed', 'seed CI95 bounds')),
      plt.Line2D([], [], ls='', marker='o', ms=8, mfc='none', mec=MUTED, mew=0.9,
                 label=L('(b) đạt mục tiêu sớm nhất', '(b) first to meet target')),
      plt.Line2D([], [], color=MUTED, lw=0.7, ls=':', label=L('(b) ngưỡng dịch vụ $u$ = 0,5', '(b) service threshold $u$ = 0.5 kWh/day')),
      plt.Line2D([], [], ls='', marker='D', ms=4, color=INK,
                 label=L('(c) TB ± CI95; đặc: $p_{\\mathrm{Holm}}$ < 0,05', '(c) mean ± CI95; filled: $p_{\\mathrm{Holm}}$ < 0.05')),
      plt.Line2D([], [], ls='', marker='o', ms=3, color='#9A9A9A', label=L('(c) từng seed', '(c) individual seeds'))]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0),
           handlelength=2.4, columnspacing=1.4)

C.PLOTS.mkdir(parents=True, exist_ok=True)
fig.savefig(C.PLOTS / f'{NAME}.pdf')
SP = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if SP:
    fig.savefig(SP / f'{NAME}.png', dpi=200)
plt.close(fig)

def ne(x, d=3):
    """Số LaTeX kiểu Anh (dấu chấm thập phân)."""
    return f'${x:.{d}f}$'


if EN:
    cap_en = (
        r'Exp3 v3: learning speed versus training budget for O1b (heat-exchanger-zone features) and O0, both through sensors '
        r'and the UKF; 10 seeds, 28 evaluation days (*200k: Exp2 v3 checkpoints). (a, b) Mean of 10 seeds; thin lines: '
        r'seed-wise CI95 bounds. Circles: smallest budget meeting $u \le 0.5$ and $p_{\mathrm{tol}} \le 0.5$~kWh/day. (c) '
        r'Seed-paired AULC differences, bootstrap CI95, Holm-adjusted $p$; v1 rows (AULC of savings, positive is better) and '
        r'v3 rows (negative is better) use different metrics. '
        rf'O1b learns feasible behaviour faster (AULC $v_{{\mathrm{{raw}}}}$ {ne(fa["mean"], 2)} '
        rf'[{ne(fa["ci95"][0], 2)}; {ne(fa["ci95"][1], 2)}], $p_{{\mathrm{{Holm}}}} = {fa["p_holm"]:.3f}$) and meets service '
        rf'and feasibility at 12\,500 instead of 50\,000 steps, but the result is fragile ($u$ = {u12:.3f}~kWh/day). AULC $u$: '
        rf'no significant difference ($p_{{\mathrm{{Holm}}}} = {fu["p_holm"]:.3f}$).')
    C.CAPTIONS.mkdir(parents=True, exist_ok=True)
    (C.CAPTIONS / f'{NAME}_caption.tex').write_text(cap_en + '\n', encoding='utf-8')
    print('Viết', NAME)
    raise SystemExit
cap = (
    r'Exp3 v3: tốc độ học theo ngân sách huấn luyện của O1b (đặc trưng vùng trao đổi nhiệt) và O0, cả hai qua cảm biến và '
    r'UKF; 10 seed, 28 ngày đánh giá (*200k: checkpoint Exp2 v3). (a, b) Trung bình 10 seed; đường mảnh: biên CI95 theo seed. '
    r'Vòng tròn: ngân sách nhỏ nhất đạt $u \le 0{,}5$ và $p_{\mathrm{tol}} \le 0{,}5$~kWh/ngày. (c) Hiệu AULC ghép cặp theo '
    r'seed, CI95 bootstrap, $p$ hiệu chỉnh Holm; hàng v1 (AULC tiết kiệm, dương là tốt hơn) và v3 (âm là tốt hơn) khác chỉ số. '
    rf'O1b học hành vi khả thi nhanh hơn (AULC $v_{{\mathrm{{raw}}}}$ {C.n(fa["mean"], 2)} {C.ci(fa["ci95"], 2)}, '
    rf'$p_{{\mathrm{{Holm}}}} = {C.n(fa["p_holm"], 3)[1:-1]}$) và đạt dịch vụ cùng khả thi ở 12\,500 thay vì 50\,000 bước, '
    rf'nhưng mong manh ($u$ = {C.n(u12, 3)[1:-1]}~kWh/ngày). AULC $u$ chưa có khác biệt có ý nghĩa '
    rf'($p_{{\mathrm{{Holm}}}} = {C.n(fu["p_holm"], 3)[1:-1]}$).')
C.CAPTIONS.mkdir(parents=True, exist_ok=True)
(C.CAPTIONS / f'{NAME}_caption.tex').write_text(cap + '\n', encoding='utf-8')
C.provenance(NAME, [FINAL, FINAL_V1] + paths, script=SCRIPT, extra={
    'hinh': f'manuscript/assets/v3/plots/{NAME}.pdf', 'kich_thuoc_mm': [180, 78], 'n_seed': 10, 'ngan_sach': B,
    'moc_200k': 'checkpoint Exp2 v3 seed 0-9 (results/v3/exp2/records), reuse200k trung_exp2 = True',
    'git_ban_ghi': GIT_REC, 'dai_mo_ta': 'CI95 Student t theo seed (mô tả)',
    'kiem': ['đường cong TB khớp duong_cong_trung_binh', 'AULC từng seed khớp family.values',
             'dat_som_nhat khớp', 'v1 lấy nguyên buoc4_kinh_te.contrasts'],
    'doi_chieu_tai_lieu': lech or 'khớp ket_qua.md 4.4, NHAT_KY 143b, ket_qua.md 2.3'})
print('Viết', NAME)
