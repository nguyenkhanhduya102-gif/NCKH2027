"""DAC TA DONG BANG CUA EXP4 — ben vung ngoai phan bo (OOD). Soan 2026-10-03 theo yeu cau."""
import json
import os

import numpy as np

from src.evaluate import EVAL_DAYS, RESULTS_DIR, BASE_CONFIG

OUT = os.path.join(RESULTS_DIR, 'exp4_robustness')

PRIMARY_QUESTION = (
    "Phat mem (phan du vat ly trong reward) co lam GIAM MUC SUY GIAM khi ra ngoai phan bo "
    "hay khong?"
)
NOT_THE_QUESTION = [
    "PCRL co tiet kiem nhat trong dieu kien OOD khong",
    "Dieu kien nao PCRL co loi the lon nhat",
    "Xep hang bon o theo chi phi khi muc dich vu khac nhau",
]

CELLS = {'00': 'rl_thuan', '10': 'reward_only', '01': 'projection_only', '11': 'pcrl_full'}
N_SEED = 20
RETRAIN_PER_SCENARIO = False
CHECKPOINT_SOURCE = os.path.join(RESULTS_DIR, 'exp2_ablation', '{cell_name}_seed{seed}')

NOMINAL_SOURCE = os.path.join(RESULTS_DIR, 'exp2_ablation', 'records')
NOMINAL_KEY = ('agg', 'unmet_kWh', 'mean')
NOMINAL_FORBIDDEN = os.path.join(RESULTS_DIR, 'exp2_ablation', 'service_recheck.json')

PRIMARY_OUTCOME = 'unmet_kWh'

SECONDARY_OUTCOMES = [
    'do_tin_cay_dich_vu',
    'total_cost_adj',
    'soc_oob_max_depth', 'soc_oob_integral',
    'unmet_hours', 'unmet_peak_kW',
]
SOC_NOMINAL_PLAN = (
    "Giai phap cho khoang trong SoC (phan bien 03/10), KHONG phat sinh luot chay nao: "
    "(a) TRUOC khi nhom N xong: bao `soc_oob_max_depth` va `soc_oob_integral` TUYET DOI tren du "
    "20 seed, KHONG tru nominal. "
    "(b) Khi chay T_nuc = 0 de lay bo dem, LUU DONG THOI hai chi so SoC cua ca 80 checkpoint; "
    "luot do tro thanh nominal cho cac chi so phu SoC -> sau do tinh duoc chenh lech ghep cap "
    "du 20 seed. "
    "(c) Nominal cua `unmet` VAN bat buoc lay tu 80 record Exp2 cu, KHONG lay tu luot (b)."
)

SECONDARY_NOMINAL_GAP = (
    "CANH BAO: `soc_oob_max_depth` va `soc_oob_integral` KHONG co trong 80 record Exp2 (chung "
    "sinh ra tu `--recheck`, chi 12 seed). Voi hai chi so nay, hoac bao cao gia tri TUYET DOI "
    "o kich ban OOD ma KHONG tru nominal, hoac gioi han ve 12 seed — phai noi ro cach nao. "
    "Ket cuc CHINH (`unmet_kWh`) khong bi anh huong: du ca 80 record."
)
RANK_COST_RULE = (
    "Exp4 CHI bao cao chi phi MO TA, luon kem muc dich vu, va KHONG BAO GIO dung chi phi de "
    "tuyen bo mot phuong phap thang. Chinh sach bo tai nhieu hon luon trong 're' mot cach gia "
    "tao, va bat ky nguong 'unmet tuong duong' nao cung la mot bac tu do them vao de lua chon "
    "sau khi thay so lieu. Cau hoi chi phi thuoc Exp2, da tra loi; Exp4 khong mo lai."
)

H_EFF_NOMINAL = BASE_CONFIG['h_eff']
T_RANGE = 0.5

GROUP_P = [
    ('h_eff_x0.5', {'h_eff': H_EFF_NOMINAL * 0.5}),
    ('h_eff_x2',   {'h_eff': H_EFF_NOMINAL * 2.0}),
]

GROUP_L = [
    ('load_110', {'load_scenario': 'hanoi_load_110'}),
]
GROUP_OVERLOAD = [
    ('overload_130', {'load_scenario': 'hanoi_overload_130'}),
]

T_NUC_SWEEP = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]
GROUP_N = [(f'T_nuc_{t:+.1f}'.replace('.', 'p'),
            {'material_overrides': {'T_freeze': t - T_RANGE, 'T_range': T_RANGE}})
           for t in T_NUC_SWEEP]

NUCLEATION_COUNTERS = ['n_nucleation_self', 'n_nucleation_neighbor']
NUCLEATION_CRITERION = (
    "Dinh truoc: hai o CO chieu (01 projection_only va 11 pcrl_full) phai co "
    "n_nucleation_self = 0 tren moi muc T_nuc va moi seed. Day la bang chung TRUC TIEP cho lap "
    "luan 'T_nuc = 0 la gia tri danh dinh co dieu kien' (NHAT_KY 30): SoC >= 0,05 nen be khong "
    "bao gio tan het, luon con da, nen ket tinh phai den tu nut ke. Neu self > 0 o o co chieu "
    "thi lap luan do BI BAC va phai ghi nhan."
)

T_NUC_NOMINAL_UNMET_FROM_EXP2 = True
T_NUC_NOMINAL_MUST_RUN_FOR_COUNTERS = True

GROUP_C = []
GROUP_C_RULE = (
    "Khi hau / bieu gia OOD NAM NGOAI pham vi Exp4. Neu sau nay chay, phai lap PHU LUC GIAO "
    "THUC MOI va duyet TRUOC khi xem bat ky ket qua nao cua no."
)

EXCLUDED = {
    'paraffin': 'Doi vat lieu la doi bai toan, khong phai nhieu loan OOD cua cung bai toan.',
    'h_eff=3000, 8000': 'Qua xa danh dinh (1/10 va 1/3,75) — khong phan biet duoc gia thuyet.',
    '--days 6 mac dinh': 'Phai dung du 28 EVAL_DAYS, neu khong thi khong ghep cap voi Exp2 duoc.',
    'mo hinh toan cuc 1 seed': 'Khong co don vi lap -> khong co CI, khong co kiem ghep cap.',
    'analyse_advantage()': 'Xep hang dieu kien theo loi the roi chon cai tot nhat = chon sau khi '
                           'thay ket qua. Phai xoa khoi script.',
}

EVAL_DAYS_EXP4 = list(EVAL_DAYS)
UNMET_TOL_KWH = 0.5

ALPHA = 0.05
PRIMARY_FAMILY = ['h_eff_x0.5', 'h_eff_x2', 'load_110']
MULTIPLICITY = 'holm'

ESTIMATOR = 'mean_R_soft_kWh_per_day'
CI_METHOD = 'bootstrap_paired_seed'
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261003
ALTERNATIVE = 'less'
EFFECT_SIZE = 'cohen_dz'

P_VALUE_METHOD = 'exact_sign_flip_mean'
N_SIGN_FLIP = 2 ** N_SEED
CI_INTERVAL = 'percentile_2.5_97.5'
REPORT_ALSO = ['median_R_soft', 'all_20_seed_values']
REPORT_RULE = (
    "Voi moi kich ban: trung binh R_soft (kWh/ngay), CI95 bootstrap PERCENTILE ghep cap "
    f"({N_BOOTSTRAP} lan, seed {BOOTSTRAP_SEED}), trung vi, du 20 gia tri seed, va Cohen dz "
    "nhu co hieu ung phu. Kiem CHINH XAC DOI DAU (du 2^20 phep), MOT PHIA H1: R_soft < 0, "
    "hieu chinh Holm tren DUNG ba kich ban "
    "cua PRIMARY_FAMILY. Cac nhom N / OVERLOAD / C bao cao hieu ung va CI, KHONG tinh p — "
    "chung la mo ta, khong phai kiem gia thuyet."
)

SEC_PER_EPISODE = 1.3
BUDGET_IS_ESTIMATE = True
RUN_ORDER_RULE = (
    "Co the chay P + L + OVERLOAD truoc (4 dieu kien). Nhung viec CO chay tiep nhom N hay "
    "khong KHONG duoc phu thuoc ket qua cua ba nhom dau — nhom N da nam trong giao thuc nay "
    "va phai chay, neu khong thi la bo do du lieu sau khi thay ket qua."
)
N_CHECKPOINT = 4 * N_SEED
HOURS_PER_CONDITION = N_CHECKPOINT * len(EVAL_DAYS_EXP4) * SEC_PER_EPISODE / 3600


def sign_flip_p(R, alternative='less'):
    """P CHINH XAC bang cach liet ke DU 2^n phep doi dau. n = 20 -> 1 048 576."""
    R = np.asarray(R, dtype=float)
    n = R.size
    obs = R.mean()
    bits = np.arange(n, dtype=np.uint32)
    cnt = 0
    CH = 1 << 16
    for start in range(0, 1 << n, CH):
        idx = np.arange(start, min(start + CH, 1 << n), dtype=np.uint32)
        sgn = 1.0 - 2.0 * ((idx[:, None] >> bits[None, :]) & 1).astype(np.float64)
        means = sgn @ R / n
        cnt += int(np.count_nonzero(means <= obs + 1e-15) if alternative == 'less'
                   else np.count_nonzero(means >= obs - 1e-15))
    return cnt / float(1 << n)


def bootstrap_ci(R, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """CI95 PERCENTILE [2,5 %; 97,5 %], lay lai mau SEED (ghep cap: 1 seed = 1 don vi)."""
    R = np.asarray(R, dtype=float)
    rng = np.random.default_rng(seed)
    bs = R[rng.integers(0, R.size, size=(n_boot, R.size))].mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cohen_dz(R):
    R = np.asarray(R, dtype=float)
    sd = R.std(ddof=1)
    return float(R.mean() / sd) if sd > 0 else float('nan')


def holm(pvals, alpha=ALPHA):
    """Holm-Bonferroni. Tra ve (p dieu chinh, bac bo) theo DUNG thu tu dau vao."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj, [a <= alpha for a in adj]


def budget():
    """Gio chay cho tung nhom. Nominal LAY LAI tu ban ghi Exp2, khong chay lai."""
    n = {'P (vat ly)': len(GROUP_P), 'L (tai kha thi)': len(GROUP_L),
         'OVERLOAD': len(GROUP_OVERLOAD), 'N (quet T_nuc)': len(GROUP_N)}
    return {k: {'n_dieu_kien': v, 'gio': v * HOURS_PER_CONDITION} for k, v in n.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    print('=' * 94)
    print('DAC TA DONG BANG EXP4 — DUYET TRUOC KHI SUA SCRIPT VA TRUOC KHI CHAY')
    print('=' * 94)
    print(f"\nCAU HOI CHINH:\n  {PRIMARY_QUESTION}")
    print("\nKHONG phai cau hoi cua Exp4:")
    for q in NOT_THE_QUESTION:
        print(f"  - {q}")
    print(f"\nTHIET KE: {len(CELLS)} o x {N_SEED} seed, ghep cap, dung checkpoint Exp2, "
          f"huan luyen lai = {RETRAIN_PER_SCENARIO}")
    print(f"KET CUC CHINH: {PRIMARY_OUTCOME}  ->  "
          f"E_soft = [(u10-u00)+(u11-u01)]/2 ; R_soft = E_soft - E_soft(nominal) ; "
          f"R_soft < 0 = phat mem co ich")
    print(f"\nTAP DANH GIA: {len(EVAL_DAYS_EXP4)} ngay (y het Exp2), nguong dich vu "
          f"{UNMET_TOL_KWH} kWh/ngay")

    print('\nDIEU KIEN:')
    for g, items in (('P vat ly', GROUP_P), ('L tai kha thi', GROUP_L),
                     ('OVERLOAD (chi dich vu)', GROUP_OVERLOAD), ('N quet T_nuc (phu)', GROUP_N)):
        print(f"  [{g}]")
        for nm, ov in items:
            print(f"      {nm:16s} {ov}")

    print('\nLOAI BO:')
    for k, v in EXCLUDED.items():
        print(f"  {k:24s} — {v}")

    print(f"\nTHONG KE: uoc luong {ESTIMATOR}; CI95 {CI_METHOD} {N_BOOTSTRAP} lan "
          f"(seed {BOOTSTRAP_SEED}); kiem mot phia '{ALTERNATIVE}' H1: R_soft < 0; "
          f"Holm tren {PRIMARY_FAMILY}; bao them {REPORT_ALSO}.")
    print(f"\nNGUON NOMINAL: {os.path.basename(NOMINAL_SOURCE)}/ (80 tep, khoa {NOMINAL_KEY}) "
          f"— KHONG dung service_recheck.json (chi 12 seed).")
    print(f"\nBO DEM KET TINH: {NUCLEATION_COUNTERS}")
    print(f"  tieu chi: {NUCLEATION_CRITERION}")
    print(f"\nCHI PHI: {RANK_COST_RULE}")
    print(f"\nGROUP_C: {GROUP_C_RULE}")
    print(f"\nTHU TU CHAY: {RUN_ORDER_RULE}")
    print(f"\nCHI SO PHU: {SECONDARY_NOMINAL_GAP}")
    print(f"\nKE HOACH NOMINAL SoC: {SOC_NOMINAL_PLAN}")
    print(f"\np-value: {P_VALUE_METHOD}, du {N_SIGN_FLIP:,} phep doi dau; CI {CI_INTERVAL}")

    b = budget()
    print(f"\nNGAN SACH ({SEC_PER_EPISODE} s/episode do thuc te, {N_CHECKPOINT} checkpoint, "
          f"{len(EVAL_DAYS_EXP4)} ngay = {HOURS_PER_CONDITION:.1f} h moi dieu kien):")
    tot = 0.0
    for k, v in b.items():
        print(f"  {k:18s} {v['n_dieu_kien']:2d} dieu kien  {v['gio']:5.1f} h")
        tot += v['gio']
    print(f"  {'TONG':18s} {'':2s}              {tot:5.1f} h   "
          f"(nominal lay lai tu Exp2, khong chay lai -> tiet kiem {HOURS_PER_CONDITION:.1f} h)")

    spec = {
        'primary_question': PRIMARY_QUESTION, 'not_the_question': NOT_THE_QUESTION,
        'cells': CELLS, 'n_seed': N_SEED, 'retrain_per_scenario': RETRAIN_PER_SCENARIO,
        'primary_outcome': PRIMARY_OUTCOME, 'secondary_outcomes': SECONDARY_OUTCOMES,
        'rank_cost_rule': RANK_COST_RULE,
        'conditions': {'P': GROUP_P, 'L': GROUP_L, 'OVERLOAD': GROUP_OVERLOAD, 'N': GROUP_N},
        'excluded': EXCLUDED, 'eval_days': EVAL_DAYS_EXP4, 'unmet_tol_kWh': UNMET_TOL_KWH,
        'alpha': ALPHA, 'primary_family': PRIMARY_FAMILY, 'multiplicity': MULTIPLICITY,
        'nominal_source': NOMINAL_SOURCE, 'nominal_key': NOMINAL_KEY,
        'nominal_forbidden': NOMINAL_FORBIDDEN,
        'estimator': ESTIMATOR, 'ci_method': CI_METHOD, 'n_bootstrap': N_BOOTSTRAP,
        'bootstrap_seed': BOOTSTRAP_SEED, 'alternative': ALTERNATIVE,
        'p_value_method': P_VALUE_METHOD, 'n_sign_flip': N_SIGN_FLIP,
        'ci_interval': CI_INTERVAL, 'soc_nominal_plan': SOC_NOMINAL_PLAN,
        'effect_size': EFFECT_SIZE, 'report_also': REPORT_ALSO,
        'nucleation_counters': NUCLEATION_COUNTERS,
        'nucleation_criterion': NUCLEATION_CRITERION,
        'T_nuc_nominal_unmet_from_exp2': T_NUC_NOMINAL_UNMET_FROM_EXP2,
        'T_nuc_nominal_must_run_for_counters': T_NUC_NOMINAL_MUST_RUN_FOR_COUNTERS,
        'group_C_rule': GROUP_C_RULE, 'run_order_rule': RUN_ORDER_RULE,
        'budget_is_estimate': BUDGET_IS_ESTIMATE,
        'secondary_nominal_gap': SECONDARY_NOMINAL_GAP,
        'report_rule': REPORT_RULE, 'budget_hours': b, 'total_hours': tot,
    }
    path = os.path.join(OUT, 'exp4_protocol.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(spec, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nDa luu -> {path}")
    print("\nCHUA CHAY GI. Doi duyet.")


if __name__ == '__main__':
    main()
