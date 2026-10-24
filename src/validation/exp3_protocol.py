"""DAC TA DONG BANG CUA EXP3 — duong cong hieu qua du lieu. Soan 2026-10-03."""
import json
import os

import numpy as np

from src.evaluate import EVAL_DAYS, RESULTS_DIR
from src.validation.exp4_protocol import (sign_flip_p, bootstrap_ci, cohen_dz, holm,
                                          N_BOOTSTRAP, BOOTSTRAP_SEED, ALPHA,
                                          UNMET_TOL_KWH)

OUT = os.path.join(RESULTS_DIR, 'exp3_data_efficiency')

PRIMARY_QUESTION = (
    "Voi CUNG mot ngan sach mau tuong tac voi twin, PCRL (phan du VAT LY) co dat hieu nang cao "
    "hon baseline thay the bang LSTM hay khong — va neu co thi can IT HON bao nhieu mau de dat "
    "cung mot muc?"
)
NOT_THE_QUESTION = [
    "PCRL co tiet kiem nhat khong (Exp2 da tra loi, va cau tra loi la KHONG)",
    "Ngan sach nao PCRL co loi the lon nhat (chon sau khi thay ket qua)",
]
IF_REFUTED = (
    "Neu PCRL KHONG can it mau hon: sua DINH HUONG, bo ve 'it du lieu hon' khoi cau chot, va "
    "bao cao exp3 nhu mot ket qua am. KHONG duoc doi dai luong do hay doi nhanh doi chieu de "
    "tim mot cach phat bieu co loi."
)

BRANCHES = {
    'pcrl':        'phat mem VAT LY + chieu cung',
    'surrogate':   'phat mem LSTM + chieu cung   (= baseline RL+LSTM, KE_HOACH 0.6)',
    'reward_only': 'phat mem VAT LY, KHONG chieu',
    'pure_rl':     'khong phat mem, khong chieu',
}
REFERENCE_BRANCH = 'surrogate'
TARGET_BRANCH = 'pcrl'

SAMPLE_ACCOUNTING = (
    "Mot 'mau twin' = mot buoc `env.step()` tren digital twin. Nhanh `surrogate` TIEU mau de "
    "thu thap du lieu khop LSTM, nen ngan sach RL cua no = ngan sach tong - so mau thu thap. "
    "Nho vay ca ba nhanh tieu DUNG BANG NHAU tong so mau twin — do la dieu kien cong bang cua "
    "toan bo thi nghiem. Neu khong tru phan thu thap thi surrogate duoc dung twin nhieu hon ma "
    "khong bi tinh, va ket luan 'PCRL can it mau hon' thanh vo nghia."
)
N_COLLECT_EPISODES_MAX = 20
COLLECT_FRACTION = 0.2
STEPS_PER_EPISODE = 720


def collect_episodes_for(budget):
    """So episode thu thap cho nhanh surrogate o mot ngan sach. Dong bang cung giao thuc."""
    return max(1, min(N_COLLECT_EPISODES_MAX,
                      int(COLLECT_FRACTION * budget / STEPS_PER_EPISODE)))


def split_budget(branch, budget):
    """(so mau thu thap, so buoc RL). Tong LUON bang `budget` voi moi nhanh."""
    if branch != 'surrogate':
        return 0, budget
    collect = collect_episodes_for(budget) * STEPS_PER_EPISODE
    return collect, budget - collect

BUDGETS = [12500, 25000, 50000, 100000, 200000]
BUDGET_MAX_REASON = (
    "Tran 200 000 buoc, KHONG phai 400 000 nhu script cu. Hai ly do:\n"
    "  (a) `buffer_size = 200 000` — o 400k thi replay buffer QUAN VONG, diem do khong cung "
    "thuat toan voi cac diem con lai nen khong nam tren cung mot duong cong.\n"
    "  (b) 200k la ngan sach huan luyen DA CHOT cua du an, dung cai Exp2 dung. Nho vay diem "
    "cuoi cua duong cong Exp3 doi chieu DUOC voi so da do o Exp2 — mot phep kiem nhat quan "
    "mien phi, va neu lech thi biet ngay la co loi."
)

N_SEED = 10
SEED_MIN = 8

PRIMARY_OUTCOME = 'aulc_saving_pct'
AULC_AXIS = 'log2_budget'

SECONDARY_OUTCOME = 'n_samples_to_reach_anchor'
ANCHOR_RULE = (
    "Moc = hieu nang cua nhanh doi chieu tai DIEM CUOI dai ngan sach (200 000 buoc), KHONG phai "
    "`max()` qua cac diem. Diem cuoi do THIET KE quy dinh (ngan sach lon nhat), khong phai do "
    "nhin vao so lieu ma chon, nen khong con cho chon tren nhieu. Tinh theo TUNG SEED roi lay "
    "bootstrap percentile — khong noi suy tren duong trung binh."
)
ANCHOR_FRACTION = 1.0
UNREACHED_IS_A_RESULT = (
    "Neu PCRL KHONG dat moc trong dai ngan sach o mot seed nao thi ban ghi cua seed do la "
    "'chua dat', va phai bao cao TY LE seed dat moc — KHONG duoc ngoai suy ra ngoai dai da "
    "chay, va KHONG duoc bo seed do khoi mau."
)

SECONDARY_OUTCOMES = ['saving_pct', 'comfort_degree_hours', 'physics_violations',
                      'unmet_kWh', 'soc_oob_max_depth']

PROJECTION_DIAGNOSTICS = ['a_raw_std', 'a_eff_std', 'proj_frac', 'proj_mean_abs', 'proj_max_abs']
PROJECTION_DIAGNOSTIC_RULE = (
    "`action_std` do a_EFFECTIVE (sau chieu, sau supervisor) nen no GIAM THUAN CO HOC khi hanh "
    "dong bi kep — KHONG chung minh duoc policy da hoc tap trung hon. Da do truc tiep: voi "
    "RuleBased (chinh sach CO DINH, a_raw giong het o hai cau hinh), bat chieu lam a_eff_std "
    "tut 0,6753 -> 0,5974 voi proj_frac = 19,6 %. Tuc muc giam -0,128 quan sat duoc o Exp2 CO "
    "THE la co hoc hoan toan. || CACH DOC KET QUA, khai bao truoc: neu MUC CAN THIEP "
    "(`proj_frac`, `proj_mean_abs`) GIAM khi ngan sach tang thi policy dang HOC mien kha thi, va "
    "do la bang chung cho ve 'cam sai giup hoc nhanh hon'. Neu a_eff_std co lai nhung muc can "
    "thiep KHONG giam thi chieu chi dang lam LAN CAN, chua chung minh duoc gi ve toc do hoc."
)

CURRICULUM_DECISION = 'giu_nguyen_theo_tong_buoc_tuong_tac'
CURRICULUM_NOTE = (
    "Giu curriculum hien tai (warmup 30 %, ramp 40 % theo TONG so buoc tuong tac voi twin); "
    "KHONG doi sang 'theo buoc hoc'. Bon ly do. "
    "(1) `learning_starts = 5000` KHONG vut 5 000 buoc do: chung vao replay buffer va duoc lay "
    "mau sau khi cap nhat bat dau, nen nhan dinh 'ngan sach 12 500 co 0 buoc hoc o lam = 0' la "
    "CHUA DAY DU — trai nghiem lam = 0 van nam trong buffer va van duoc dung. "
    "(2) Warmup dang tinh theo SO LAN TUONG TAC VOI TWIN, dung don vi ma Exp3 goi la ngan sach "
    "du lieu; doi don vi la doi dinh nghia truc hoanh cua chinh thi nghiem. "
    "(3) Sua rieng cho Exp3 thi PCRL o Exp3 khac PCRL o Exp2, MAT phep doi chieu tai 200 000 "
    "buoc, va de bi phan bien la thay thuat toan SAU KHI thay Exp2 bat loi. "
    "(4) Curriculum moi chua chac tot hon; no chi doi THOI DIEM ap dung phat mem. "
    "BU LAI: luu LICH SU lam thuc te o tung ngan sach (`lambda_history` trong moi ban ghi) de "
    "doc duoc tac tu that su chiu lam nao. Curriculum theo buoc hoc, neu can, chi la PHAN TICH "
    "DO NHAY RIENG sau khi Exp3 chinh thuc xong."
)

EVAL_DAYS_EXP3 = list(EVAL_DAYS)
CONTRASTS = {
    'D_source':     (TARGET_BRANCH, REFERENCE_BRANCH),
    'D_projection': (TARGET_BRANCH, 'reward_only'),
    'vs_pure_rl':   (TARGET_BRANCH, 'pure_rl'),
}
PRIMARY_CONTRAST = 'D_source'
PRIMARY_FAMILY = ['D_source', 'D_projection']
P_VALUE_METHOD = 'exact_sign_flip_mean'
ALTERNATIVE = 'greater'
CI_INTERVAL = 'percentile_2.5_97.5'

EXCLUDED = {
    'compute_reduction() cu': 'level = max(y_ref) la chon sau khi thay ket qua; khong CI.',
    'ngan sach 400k': 'vuot buffer_size = 200k -> khong cung thuat toan voi cac diem khac.',
    '--seeds 3': 'duoi chuan >= 8 seed cua du an.',
    'trung binh theo ngan sach roi so hai duong': 'nem di cau truc ghep cap theo seed.',
    'projection_only': 'Exp2 da co day du 2x2; them vao la lap lai Exp2 o nam ngan sach.',
    'action_std mot minh': 'do a_effective nen giam co hoc khi bi kep; phai kem muc can thiep.',
}

MIN_PER_200K = 19.6


def budget_hours(n_seed=N_SEED, branches=tuple(BRANCHES), budgets=tuple(BUDGETS)):
    steps = sum(budgets) * len(branches) * n_seed
    return steps, steps / 200000.0 * MIN_PER_200K / 60.0


def aulc(budgets, values):
    """Tich phan hinh thang theo log2(ngan sach), chia cho be rong dai -> van don vi %."""
    x = np.log2(np.asarray(budgets, dtype=float))
    y = np.asarray(values, dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def samples_to_reach(budgets, values, level):
    """So mau nho nhat de dat `level`, noi suy TUYEN TINH tren truc log2 GIUA HAI DIEM KE."""
    x = np.log2(np.asarray(budgets, dtype=float))
    y = np.asarray(values, dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    hit = np.where(y >= level)[0]
    if hit.size == 0:
        return None
    i = int(hit[0])
    if i == 0:
        return float(2.0 ** x[0])
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    xs = x0 + (level - y0) * (x1 - x0) / max(y1 - y0, 1e-12)
    return float(2.0 ** xs)


def main():
    os.makedirs(OUT, exist_ok=True)
    print('=' * 94)
    print('DAC TA DONG BANG EXP3 — DUYET TRUOC KHI SUA SCRIPT VA TRUOC KHI CHAY')
    print('=' * 94)
    print(f"\nCAU HOI CHINH:\n  {PRIMARY_QUESTION}")
    print("\nKHONG phai cau hoi cua Exp3:")
    for q in NOT_THE_QUESTION:
        print(f"  - {q}")
    print(f"\nNEU BI BAC BO:\n  {IF_REFUTED}")

    print(f"\nBA NHANH (cung ngan sach mau twin):")
    for k, v in BRANCHES.items():
        mark = ' <- DOI CHIEU' if k == REFERENCE_BRANCH else (' <- MUC TIEU' if k == TARGET_BRANCH else '')
        print(f"  {k:10s} {v}{mark}")
    print(f"\nKE TOAN MAU:\n  {SAMPLE_ACCOUNTING}")
    print(f"  Phan bo (tran {int(COLLECT_FRACTION * 100)} % ngan sach, toi da "
          f"{N_COLLECT_EPISODES_MAX} episode):")
    for b_ in BUDGETS:
        c, r = split_budget('surrogate', b_)
        print(f"    {b_:7,d}: thu thap {c:6,d} ({c // STEPS_PER_EPISODE:2d} ep) + RL "
              f"{r:7,d} = {c + r:7,d}  " + ('OK' if c + r == b_ else 'LECH'))

    print(f"\nNGAN SACH: {BUDGETS}")
    print(f"  {BUDGET_MAX_REASON}")
    print(f"\nSEED: {N_SEED} (toi thieu {SEED_MIN})")

    print(f"\nDAI LUONG CHINH: {PRIMARY_OUTCOME} tren truc {AULC_AXIS}")
    for _nm, (_t, _r) in CONTRASTS.items():
        _tag = ' (HO KIEM CHINH)' if _nm in PRIMARY_FAMILY else ''
        print(f"  {_nm:13s} = AULC[{_t}] - AULC[{_r}]{_tag}")
    print(f"\nCHAN DOAN CHIEU: {PROJECTION_DIAGNOSTICS}")
    print(f"  {PROJECTION_DIAGNOSTIC_RULE}")
    print(f"\nCURRICULUM: {CURRICULUM_DECISION}")
    print(f"  {CURRICULUM_NOTE}")
    print(f"\nDAI LUONG PHU: {SECONDARY_OUTCOME}")
    print(f"  {ANCHOR_RULE}")
    print(f"  {UNREACHED_IS_A_RESULT}")

    print(f"\nTHONG KE: {P_VALUE_METHOD}, mot phia '{ALTERNATIVE}', CI {CI_INTERVAL} "
          f"({N_BOOTSTRAP} lan, seed {BOOTSTRAP_SEED}), Holm tren {PRIMARY_FAMILY}. "
          f"Dung lai nguyen ham cua exp4_protocol.")
    print(f"TAP DANH GIA: {len(EVAL_DAYS_EXP3)} ngay — y het Exp2 va Exp4.")

    print('\nLOAI BO:')
    for k, v in EXCLUDED.items():
        print(f"  {k:42s} — {v}")

    steps, hours = budget_hours()
    print(f"\nNGAN SACH TINH TOAN (trung vi {MIN_PER_200K} phut / 200k buoc, do tren 80 ban ghi Exp2):")
    print(f"  {len(BRANCHES)} nhanh x {len(BUDGETS)} ngan sach x {N_SEED} seed "
          f"= {len(BRANCHES) * len(BUDGETS) * N_SEED} lan huan luyen")
    print(f"  {steps:,} buoc  ->  ~{hours:.0f} h = {hours / 24:.1f} ngay  (UOC TINH thuc nghiem)")
    s_old, h_old = budget_hours(budgets=(20000, 50000, 100000, 200000, 400000))
    print(f"  (script cu voi diem 400k: {s_old:,} buoc ~{h_old:.0f} h — tran 200k tiet kiem "
          f"{h_old - hours:.0f} h VA lam duong cong nhat quan)")

    spec = {k: v for k, v in globals().items()
            if k.isupper() and not k.startswith('_')
            and isinstance(v, (str, int, float, bool, list, dict, tuple))}
    spec['n_train_runs'] = len(BRANCHES) * len(BUDGETS) * N_SEED
    spec['total_steps'] = steps
    spec['est_hours'] = hours
    path = os.path.join(OUT, 'exp3_protocol.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(spec, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nDa luu -> {path}")
    print("\nCHUA CHAY GI. Doi duyet.")


if __name__ == '__main__':
    main()
