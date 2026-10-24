"""QUET TAT DINH — dac trung hoa vat ly bang bo dieu khien KHONG CO THAM SO HOC."""
import argparse
import datetime
import json
import os
import statistics as st

from src.evaluate import (evaluate_method, make_rulebased_policy, make_baseline_policy,
                          make_rulebased_spreading_policy, make_mpc_policy, evaluate_no_tes,
                          EVAL_DAYS, REP_DAY, RESULTS_DIR)
from src.stats import improvement_pct

OUT = os.path.join(RESULTS_DIR, 'sweep_deterministic')
REC = os.path.join(OUT, 'records')

T_RANGE = 0.5
T_NUC = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]
H_EFF_NOMINAL = 30000.0

CONDITIONS = (
    [('nominal', {})]
    + [(f'T_nuc_{t:+.1f}'.replace('.', 'p'),
        {'material_overrides': {'T_freeze': t - T_RANGE, 'T_range': T_RANGE}})
       for t in T_NUC if t != 0.0]
    + [('h_eff_x0.5', {'h_eff': H_EFF_NOMINAL * 0.5}),
       ('h_eff_x2', {'h_eff': H_EFF_NOMINAL * 2.0}),
       ('load_110', {'load_scenario': 'hanoi_load_110'}),
       ('overload_130', {'load_scenario': 'hanoi_overload_130'})]
)

CONTROLLERS = {
    'RuleBased': make_rulebased_policy,
    'RuleBased-Spreading': make_rulebased_spreading_policy,
    'MPC': make_mpc_policy,
    'Idle': make_baseline_policy,
}

METRICS = ['total_cost_adj', 'unmet_kWh', 'unmet_hours', 'unmet_peak_kW',
           'soc_out_of_bounds', 'soc_oob_max_depth', 'soc_oob_integral',
           'tes_violations', 'physics_violations', 'eta_TES', 'avg_SoC', 'action_std',
           'n_nucleation_self', 'n_nucleation_neighbor', 'T_nuc', 'T_freeze_used']


def path_of(ctrl, cond):
    return os.path.join(REC, f'{ctrl}__{cond}.json')


def run_one(ctrl, cond_name, over, days):
    ov = dict(over)
    load = ov.pop('load_scenario', 'hanoi')
    price = ov.pop('price_scenario', 'tou_evn')
    per_day, agg, _t = evaluate_method(CONTROLLERS[ctrl](), safety=False, days=days,
                                       price_scenario=price, load_scenario=load,
                                       rep_day=REP_DAY, overrides=ov or None)
    slim = [{'day': m['day'], **{k: m.get(k) for k in METRICS}} for m in per_day]
    return {k: agg[k] for k in METRICS if k in agg}, slim


def main():
    ap = argparse.ArgumentParser(description='Quet tat dinh — khong co tham so hoc')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--only-controllers', nargs='+', default=None, choices=sorted(CONTROLLERS))
    args = ap.parse_args()
    os.makedirs(REC, exist_ok=True)
    days = list(EVAL_DAYS)
    ctrls = args.only_controllers or list(CONTROLLERS)

    print('=' * 86)
    print(f'QUET TAT DINH — {len(ctrls)} bo dieu khien x {len(CONDITIONS)} dieu kien x '
          f'{len(days)} ngay')
    print('  Khong co tham so hoc -> ket qua SONG SOT qua moi phien ban tac tu.')
    print('=' * 86)

    base_path = os.path.join(OUT, 'no_tes_baseline.json')
    if args.resume and os.path.exists(base_path):
        bc = json.load(open(base_path, encoding='utf-8'))['total_cost_adj']
    else:
        _p, b, _r = evaluate_no_tes(days=days, rep_day=REP_DAY)
        bc = b['total_cost_adj']['mean']
        json.dump({'total_cost_adj': bc, 'days': days}, open(base_path, 'w', encoding='utf-8'),
                  indent=2, default=float)
    print(f"No-TES (mau so chung): {bc:,.0f}\n")

    done = skipped = 0
    for ctrl in ctrls:
        for cond, over in CONDITIONS:
            p = path_of(ctrl, cond)
            if args.resume and os.path.exists(p):
                skipped += 1
                continue
            t0 = datetime.datetime.now()
            agg, per_day = run_one(ctrl, cond, over, days)
            rec = {'controller': ctrl, 'condition': cond, 'overrides': over, 'days': days,
                   'baseline_cost': bc,
                   'saving_pct': improvement_pct(agg['total_cost_adj']['mean'], bc),
                   'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                   'agg': agg, 'per_day': per_day}
            tmp = p + '.tmp'
            json.dump(rec, open(tmp, 'w', encoding='utf-8'), indent=2, default=float)
            os.replace(tmp, p)
            done += 1
            dt = (datetime.datetime.now() - t0).total_seconds()
            tv = agg.get('tes_violations', {}).get('mean', float('nan'))
            sf = st.mean([d['n_nucleation_self'] for d in per_day])
            print(f"  {ctrl:20s} {cond:14s} tiet kiem {rec['saving_pct']:+6.2f} %  "
                  f"tes_viol {tv:7.1f}  self {sf:6.2f}  unmet {agg['unmet_kWh']['mean']:7.3f}  "
                  f"({dt:.0f} s)", flush=True)
    print(f"\nXong: {done} moi, {skipped} bo qua. -> {REC}")


if __name__ == '__main__':
    main()
