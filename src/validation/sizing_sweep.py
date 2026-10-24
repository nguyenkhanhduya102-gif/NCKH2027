"""QUET KICH THUOC — ban do khong gian THIET KE (r_E x r_P), khong co tham so hoc nao."""
import argparse
import datetime
import json
import os
import time

from src.evaluate import evaluate_method, make_rulebased_policy, EVAL_DAYS, REP_DAY, RESULTS_DIR
from src.stats import improvement_pct

OUT = os.path.join(RESULTS_DIR, 'sizing_sweep')
REC = os.path.join(OUT, 'records')

RE_NOM, VOL_NOM = 0.503, 12.69
RP_NOM, PDIS_NOM, PCHG_NOM = 0.30, 230.0, 195.0

R_E = [0.25, 0.3125, 0.375, 0.4375, 0.50]
R_P = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

METRICS = ['total_cost_adj', 'unmet_kWh', 'unmet_hours', 'unmet_peak_kW',
           'soc_out_of_bounds', 'soc_oob_max_depth', 'soc_oob_integral',
           'tes_violations', 'physics_violations', 'eta_TES', 'avg_SoC']


def cau_hinh(r_e, r_p):
    """Doi (r_E, r_P) thanh override cua env. Mot ty so -> mot bo tham so thiet ke."""
    k_p = r_p / RP_NOM
    return {
        'pcm_volume': VOL_NOM * r_e / RE_NOM,
        'P_discharge_max': PDIS_NOM * k_p,
        'P_charge_max': PCHG_NOM * k_p,
        'hx_area_scale': k_p,
    }


def ten(r_e, r_p):
    return f'rE{r_e:.4f}_rP{r_p:.2f}'.replace('.', 'p')


def chay_mot(r_e, r_p, days):
    ov = cau_hinh(r_e, r_p)
    per_day, agg, _t = evaluate_method(make_rulebased_policy(), safety=False, days=days,
                                       rep_day=REP_DAY, overrides=ov)
    slim = [{'day': m['day'], **{k: m.get(k) for k in METRICS}} for m in per_day]
    return {k: agg[k] for k in METRICS if k in agg}, slim, ov


def main():
    ap = argparse.ArgumentParser(description='Quet khong gian thiet ke r_E x r_P')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--days', type=int, default=EVAL_DAYS)
    ap.add_argument('--limit', type=int, default=None, help='chay thu N o dau tien')
    args = ap.parse_args()

    os.makedirs(REC, exist_ok=True)
    o = [(e, p) for e in R_E for p in R_P]
    if args.limit:
        o = o[:args.limit]
    print(f'QUET KICH THUOC — {len(R_E)} muc r_E x {len(R_P)} muc r_P = {len(o)} o, '
          f'{len(args.days) if hasattr(args.days, chr(95)+chr(95)+"len"+chr(95)+chr(95)) else args.days} ngay, bo dieu khien TAT DINH')

    moi = bo = 0
    for r_e, r_p in o:
        f = os.path.join(REC, ten(r_e, r_p) + '.json')
        if args.resume and os.path.exists(f):
            bo += 1
            continue
        t0 = time.time()
        agg, slim, ov = chay_mot(r_e, r_p, args.days)
        base = agg.get('total_cost_adj', {}).get('mean')
        rec = {'r_E': r_e, 'r_P': r_p, 'overrides': ov, 'days': args.days,
               'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
               'agg': agg, 'per_day': slim}
        tmp = f + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, f)
        moi += 1
        print(f"  r_E {r_e:.4f}  r_P {r_p:.2f}  chi phi {base:12.0f}  "
              f"thieu lanh {agg.get('unmet_kWh', {}).get('mean', float('nan')):7.3f}  "
              f"vi pham {agg.get('tes_violations', {}).get('mean', float('nan')):7.1f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f'Xong: {moi} moi, {bo} bo qua. -> {REC}')


if __name__ == '__main__':
    main()
