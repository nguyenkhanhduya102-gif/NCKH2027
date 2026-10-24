"""PHAN TICH LUC KIEM DINH truoc Pha B — chot voi."""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats as sps

from src.evaluate import (make_env, make_baseline_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy, make_mpc_policy,
                          run_episode, EVAL_DAYS, RESULTS_DIR, P_CHILLER_NO_TES, BASE_CONFIG)

N_SEEDS = (4, 5, 6, 8, 10, 12, 15, 20)
EFFECTS_PP = (0.25, 0.5, 1.0, 1.3)
SIGMA_SEED_PP = (0.25, 0.5, 1.0)
ALPHA = 0.05
N_SIM = 4000


def eval_noise(days):
    methods = {
        'No-TES': (make_baseline_policy(), {'P_chiller_max': P_CHILLER_NO_TES}, False),
        'RuleBased': (make_rulebased_policy(), None, False),
        'RuleBased-Spr': (make_rulebased_spreading_policy(), None, False),
        'MPC': (make_mpc_policy(), None, False),
    }
    per_day = {}
    for name, (pol, ov, saf) in methods.items():
        per_day[name] = np.array([
            run_episode(make_env(safety=saf, overrides=ov), d, pol)[1]['total_cost_adj']
            for d in days])
    print("A. NHIEU DANH GIA GIUA NGAY (phuong phap TAT DINH — khong chua bien thien seed)")
    print(f"   {'cap so sanh':28s} {'hieu tb (d.p.t.)':>17} {'SD hieu':>9} {'SD/|hieu|':>10} "
          f"{'Wilcoxon p':>11}")
    base = per_day['No-TES']
    pairs = [('No-TES vs RuleBased', 'No-TES', 'RuleBased'),
             ('RuleBased vs Spreading', 'RuleBased', 'RuleBased-Spr'),
             ('RuleBased vs MPC', 'RuleBased', 'MPC')]
    out = {}
    for label, a, b in pairs:
        diff_pp = 100.0 * (per_day[a] - per_day[b]) / base
        p = sps.wilcoxon(per_day[a], per_day[b]).pvalue if np.any(per_day[a] != per_day[b]) else 1.0
        out[label] = diff_pp
        m, s = diff_pp.mean(), diff_pp.std(ddof=1)
        fmt = f"{m:17.3f} {s:9.3f}" if abs(m) >= 1e-3 else f"{m:17.2e} {s:9.2e}"
        print(f"   {label:28s} {fmt} {s/max(abs(m),1e-12):10.2f} {p:11.4f}")
    print(f"   -> n = {len(days)} ngay. Ghep cap theo ngay khu phan lon bien thien tai/thoi tiet;")
    print(f"      SD con lai la nhieu danh gia THUAN, khong phai bien thien giua seed.")

    s_mpc = out['RuleBased vs MPC'].std(ddof=1)
    se = s_mpc / np.sqrt(len(days))
    print(f"\n   Sai so chuan cua HIEU TRUNG BINH = SD_ngay / sqrt(n_ngay) = {s_mpc:.3f} /"
          f" sqrt({len(days)}) = {se:.3f} d.p.t.")
    print(f"   -> Doc dung: day la do CHINH XAC cua mot con so trung binh, KHONG phai san duoi cua")
    print(f"      SD giua seed. Voi bo dieu khien tat dinh va cung tap ngay, SD giua seed = 0.")
    print(f"      Tang so ngay van dang gia: no giam bat dinh theo ngay va giam phan bien thien do")
    print(f"      TUONG TAC policy-ngay (hai seed manh/yeu o nhung ngay khac nhau), nhung khong the")
    print(f"      tuyen bo no 'ha mot san seed' tu {se:.2f} xuong mot muc thap hon.")
    return out, se


def seed_variance_sources():
    print("\nB. BIEN THIEN GIUA SEED — co checkpoint hop le khong?")
    keys = ('n_modules', 'P_discharge_max', 'P_charge_max', 'P_chiller_max',
            'COP_direct', 'COP_charge', 'floor_area')
    want = {k: BASE_CONFIG.get(k) for k in keys}
    found = sorted(glob.glob(os.path.join(RESULTS_DIR, '**', '*.config.json'), recursive=True))
    if not found:
        print("   Khong co <model>.config.json nao -> CHUA CO du lieu seed.")
        print("   => KHONG uoc luong sigma_seed; bao cao duong cong ngan sach (phan C/D).")
        return None
    ok = []
    for p in found:
        try:
            cfg = json.load(open(p, encoding='utf-8')).get('env_config_eval', {})
        except Exception:
            continue
        mism = {k: (cfg.get(k), want[k]) for k in keys if cfg.get(k) != want[k]}
        tag = 'HOP LE' if not mism else f"BO: lech {sorted(mism)}"
        print(f"   {os.path.basename(p):40s} {tag}")
        if not mism:
            ok.append(p)
    if not ok:
        print("   => Moi checkpoint deu truoc khi doi quy mo -> KHONG dung duoc (KE_HOACH 2.4).")
    return ok or None


def wilcoxon_min_p():
    print("\nC. GIOI HAN CUA WILCOXON GHEP CAP (hai phia, chinh xac) — kiem bang tinh toan")
    print(f"   {'n cap':>6} {'p nho nhat co the':>19} {'dat duoc alpha=0,05?':>22}")
    for n in range(4, 13):
        x = np.arange(1, n + 1, dtype=float)
        p = sps.wilcoxon(x, np.zeros(n), mode='exact').pvalue
        print(f"   {n:6d} {p:19.4f} {'CO' if p < ALPHA else 'KHONG':>22}")
    print("   -> phan bien dung: n = 5 KHONG THE dat p < 0,05 du ca nam hieu cung dau (p_min = 0,0625).")
    print("      Chuan '>= 5 seed' trong KE_HOACH la KHONG DU cho Wilcoxon hai phia. Toi thieu 6.")


def power_curve():
    print("\nD. LUC KIEM DINH (Wilcoxon ghep cap, hai phia, alpha = 0,05; mo phong)")
    rng = np.random.default_rng(0)
    print(f"   Chuan hoa: delta = hieu ung / SD cua HIEU SO GHEP CAP giua seed")
    print(f"   (khong phai SD rieng cua tung phuong phap — xem chu thich trong ma nguon).")
    print(f"   {'n seed':>7} " + " ".join(f"{f'd={d}':>8}" for d in (0.25, 0.5, 0.75, 1.0, 1.5)))
    table = {}
    for n in N_SEEDS:
        row = []
        for d in (0.25, 0.5, 0.75, 1.0, 1.5):
            x = rng.normal(d, 1.0, size=(N_SIM, n))
            rej = 0
            for i in range(N_SIM):
                if np.all(x[i] == 0):
                    continue
                rej += sps.wilcoxon(x[i], mode='exact' if n <= 12 else 'approx').pvalue < ALPHA
            row.append(rej / N_SIM)
        table[n] = row
        print(f"   {n:7d} " + " ".join(f"{v:8.2f}" for v in row))
    print("   -> Doc: can luc >= 0,80. Voi delta = 0,5 phai co >= 15 seed; delta = 1,0 can 8-10.")

    print("\n   Quy doi sang DIEM PHAN TRAM (phu thuoc SD cua HIEU SO GHEP CAP — CHUA DO DUOC, xem B;")
    print("   ba muc duoi day la GIA DINH de ve duong cong ngan sach, khong phai so do duoc):")
    print(f"   {'SD hieu so':>10} " + " ".join(f"{f'{e} d.p.t.':>11}" for e in EFFECTS_PP))
    for s in SIGMA_SEED_PP:
        cells = []
        for e in EFFECTS_PP:
            d = e / s
            need = next((n for n in N_SEEDS
                         if np.interp(d, (0.25, 0.5, 0.75, 1.0, 1.5), table[n]) >= 0.80), None)
            cells.append(f"{need if need else '>20':>11}")
        print(f"   {s:10.2f} " + " ".join(cells))
    print("   (so seed can de dat luc 0,80; '>20' = ngoai dai da mo phong)")


def exp2_design():
    print("\nE. EXP2 LA THIET KE 2x2 — ba dai luong, ba muc yeu cau khac nhau")
    print("   y[phat mem, chieu cung], moi o mot cau hinh, do tren CUNG mot seed:")
    print("     hieu ung chinh PHAT MEM  = (y11 + y10)/2 - (y01 + y00)/2")
    print("     hieu ung chinh CHIEU CUNG= (y11 + y01)/2 - (y10 + y00)/2")
    print("     TUONG TAC                = y11 - y10 - y01 + y00")
    print("   PHUONG SAI cua TUONG TAC (sua theo phan bien 23/09):")
    print("     Var(y11 - y10 - y01 + y00) = tong 4 phuong sai + TOAN BO cac so hang hiep phuong sai")
    print("     Bon o dung CUNG seed, CUNG ngay, CUNG nhieu moi truong nen chung CO TUONG QUAN.")
    print("     => KHONG duoc noi 'tuong tac can gap 4 lan seed': con so 4*sigma^2 chi dung khi bon")
    print("        o DOC LAP. Voi ghep cap, phuong sai co the NHO HON hoac LON HON 4*sigma^2, tuy")
    print("        dau cua cac hiep phuong sai. CHI du lieu pilot ghep cap moi xac dinh duoc.")
    print("   => Ke hoach: chay 6 seed dau CHI de uoc luong phuong sai cua cac HIEU SO GHEP CAP")
    print("      (ca ba dai luong tren), chua ket luan hieu qua; roi moi chot ngan sach seed.")
    print("   => Bat buoc GHEP CAP: dung CUNG seed huan luyen, CUNG ngay danh gia, CUNG nhieu moi")
    print("      truong cho ca bon o — neu khong, phuong sai ghep cap khong giam va bang tren vo dung.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, nargs='+', default=EVAL_DAYS)
    ap.add_argument('--skip-eval', action='store_true', help='bo qua phan A (cham)')
    args = ap.parse_args()
    print("=" * 96)
    print("PHAN TICH LUC KIEM DINH — lam TRUOC A6 va truoc khi huan luyen")
    print("=" * 96)
    if not args.skip_eval:
        eval_noise(args.days)
    seed_variance_sources()
    wilcoxon_min_p()
    power_curve()
    exp2_design()
    print("\nKET LUAN (chot voi phan bien 23/09):")
    print("  - '>= 5 seed' trong KE_HOACH bi loai: n = 5 KHONG THE dat p < 0,05 (phan C).")
    print("  - Chuan moi: TOI THIEU 8 seed, ngan sach du kien 10 seed.")
    print("  - Sau 6 seed dau: CHI uoc luong phuong sai cua cac hieu so ghep cap, chua ket luan.")
    print("  - Neu luc du kien chua du, tang theo ke hoach dinh truoc: 12 -> 15 -> toi da 20.")
    print("  - Moi ket qua bao cao KEM CO HIEU UNG va CI95, khong chi p-value.")
    print(f"  - Tap danh gia da chot: {len(EVAL_DAYS)} ngay (24 ap dung cao diem + 4 Chu nhat).")


if __name__ == '__main__':
    main()
