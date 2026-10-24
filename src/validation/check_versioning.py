"""Kiem thu co `--pcrl-version` — chay TRUOC khi dong bang v2 va chay A6."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import RESULTS_DIR
from src.experiments import exp2_ablation as E2
from src.experiments import exp3_data_efficiency as E3
from src.experiments import exp4_robustness as E4
from src.experiments.versioning import results_root
from src.validation import exp3_protocol as P3
from src.validation import exp4_protocol as P4
from src.validation import exp2_v2_protocol as P2
from src.validation import exp3_v2_protocol as P3V2
from src.validation import exp4_v2_protocol as P4V2

IGNORE = {'git', 'src_dirty'}


def _rec(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)['fingerprint']


def _same_except_git(new, old):
    keys = (set(new) | set(old)) - IGNORE
    return sorted(k for k in keys if new.get(k) != old.get(k))


def main():
    res = {}

    v1 = results_root('v1')
    res['V1_paths_v1_unchanged'] = (
        os.path.join(v1, 'exp2_ablation') == os.path.join(RESULTS_DIR, 'exp2_ablation')
        and os.path.join(v1, os.path.basename(P3.OUT)) == P3.OUT
        and os.path.join(v1, os.path.basename(P4.OUT)) == P4.OUT
        and os.path.join(v1, 'exp2_ablation', os.path.basename(P4.NOMINAL_SOURCE))
        == P4.NOMINAL_SOURCE)

    r2 = _rec(os.path.join(RESULTS_DIR, 'exp2_ablation', 'records', '11_pcrl_full_seed0.json'))
    a = SimpleNamespace(timesteps=r2['timesteps'], lam=r2['lam'], algorithm=r2['algorithm'],
                        pilot=r2['pilot'], pcrl_version='v1')
    f2_v1 = E2.run_fingerprint(a, r2['days'])
    d2 = _same_except_git(f2_v1, r2)

    r3 = _rec(os.path.join(P3.OUT, 'records', 'pcrl_b100000_s0.json'))
    f3_v1 = E3.run_fingerprint('pcrl', 100000, r3['lam'], r3['algorithm'])
    d3 = _same_except_git(f3_v1, r3)

    r4 = _rec(os.path.join(P4.OUT, 'records', 'T_nuc_+0p0__00_rl_thuan_seed0.json'))
    f4_v1 = E4.run_fingerprint(r4['condition'], r4['overrides'], r4['checkpoint'])
    d4 = _same_except_git(f4_v1, r4)
    res['V2_v1_fingerprint_matches_records'] = (
        not d2 and not d3 and not d4
        and all('pcrl_version' not in f for f in (f2_v1, f3_v1, f4_v1)))
    if d2 or d3 or d4:
        print(f'  lech dau tay v1: exp2 {d2} | exp3 {d3} | exp4 {d4}')

    a2 = SimpleNamespace(**{**vars(a), 'pcrl_version': 'v2'})
    f2_v2 = E2.run_fingerprint(a2, r2['days'])
    f3_v2 = E3.run_fingerprint('pcrl', 100000, r3['lam'], r3['algorithm'], 'v2')
    E4.PCRL_VERSION = 'v2'
    f4_v2 = E4.run_fingerprint(r4['condition'], r4['overrides'], r4['checkpoint'])
    E4.PCRL_VERSION = 'v1'
    res['V3_v2_fingerprint_differs'] = (
        _same_except_git(f2_v2, f2_v1) == ['pcrl_version', 'protocol']
        and f2_v2['protocol'] == P2.protocol_fingerprint()
        and _same_except_git(f3_v2, f3_v1) == ['pcrl_version', 'protocol_v2']
        and f3_v2['protocol_v2'] == P3V2.protocol_fingerprint()
        and _same_except_git(f4_v2, f4_v1) == ['pcrl_version', 'protocol_v2']
        and f4_v2['protocol_v2'] == P4V2.protocol_fingerprint())
    res['V3b_exp2_algo_keys_include_version'] = 'pcrl_version' in E2.ALGO_KEYS and \
        'pcrl_version' in E3.FP_KEYS and 'pcrl_version' in E4.FP_KEYS

    v2 = results_root('v2')
    v2_paths = [os.path.join(v2, n) for n in ('exp2_ablation', os.path.basename(P3.OUT),
                                              os.path.basename(P4.OUT))]
    v1_paths = [os.path.join(RESULTS_DIR, 'exp2_ablation'), P3.OUT, P4.OUT]
    res['V4_v2_paths_separate'] = (
        v2 == os.path.join(RESULTS_DIR, 'v2')
        and all(p.startswith(v2 + os.sep) for p in v2_paths)
        and not set(v2_paths) & set(v1_paths))

    E4.PCRL_VERSION, E4.EXP2_DIR = 'v2', os.path.join(RESULTS_DIR, 'exp2_ablation')
    try:
        E4.preflight([0])
        res['V5_exp4_v2_rejects_v1_checkpoint'] = False
    except SystemExit as e:
        res['V5_exp4_v2_rejects_v1_checkpoint'] = 'PCRL v1' in str(e)
    finally:
        E4.PCRL_VERSION = 'v1'

    try:
        E3.train_branch('surrogate', 12500, 0, 0.1, 'SAC', 'v2')
        res['V6_exp3_v2_rejects_surrogate'] = False
    except SystemExit as e:
        res['V6_exp3_v2_rejects_surrogate'] = 'surrogate' in str(e)

    good = {k: 0.0 for k in P2.REQUIRED_DAY_METRICS}
    ok_good = True
    try:
        P2.require_day_metrics([{**good, 'day': 1}])
    except SystemExit:
        ok_good = False
    stops = []
    for bad in ({k: v for k, v in good.items() if k != 'unmet_kWh'},
                {**good, 'p_phys_excess_kWh_raw': float('nan')},
                {**good, 'proj_frac': None}):
        try:
            P2.require_day_metrics([{**bad, 'day': 1}])
            stops.append(False)
        except SystemExit:
            stops.append(True)
    res['V7_C2_stops_on_missing_or_nan'] = ok_good and all(stops)

    nan = float('nan')
    normal = {**good, 'ovl_day': 0.0, **{k: nan for k in P2.REQUIRED_ON_OVERLOAD_DAYS}}
    ovl_ok = {**good, 'ovl_day': 1.0, **{k: 1.0 for k in P2.REQUIRED_ON_OVERLOAD_DAYS}}
    ovl_bad = {**ovl_ok, 'ovl_soc_onset': nan}
    v10 = []
    for row, should_stop in ((normal, False), (ovl_ok, False), (ovl_bad, True)):
        try:
            P2.require_day_metrics([{**row, 'day': 1}])
            v10.append(not should_stop)
        except SystemExit:
            v10.append(should_stop)
    res['V10_overload_metrics_conditional'] = all(v10)

    p11 = subprocess.run([sys.executable, '-m', 'src.experiments.exp3_data_efficiency',
                          '--pcrl-version', 'v2', '--only-budgets', '200000'],
                         cwd=os.path.dirname(RESULTS_DIR), capture_output=True, text=True, timeout=600)
    res['V11_exp3_v2_real_run_must_match_protocol'] = (p11.returncode != 0
                                                       and 'lech giao thuc' in (p11.stderr + p11.stdout))

    import numpy as np
    from src.validation import exp3_v2_final as F3
    fake = {}
    for b in ('pcrl', 'reward_only', 'pure_rl'):
        for g in P3V2.BUDGETS_ALL:
            for sd in P3V2.SEEDS:
                r = json.load(open(os.path.join(P3V2.EXP3_V1_REC, f'{b}_b{g}_s{sd}.json'), encoding='utf-8'))
                pdays = [{**d, 'tes_violations': d.get('tes_violations', 0.0)} for d in r['per_day']]
                cell = {'saving': r['saving_pct'], 'per_day': pdays}
                for ver in (('ref',) if b == 'pure_rl' else ('v1', 'v2')):
                    fake[(ver, b, g, sd)] = cell
    real_collect, real_out = F3.collect, F3.OUT
    try:
        F3.collect = lambda: (fake, {'gia_lap': True})
        F3.OUT = os.path.join(os.path.dirname(RESULTS_DIR), 'logs', '_check_exp3_v2_final.json')
        F3.main()
        out = json.load(open(F3.OUT, encoding='utf-8'))
        fam = out['4_ho_H2b']
        res['V12_exp3_v2_final_synthetic_zero'] = (
            all(abs(fam[k]['mean']) < 1e-12 and fam[k]['p_holm'] == 1.0 for k in ('G_pcrl', 'G_reward'))
            and out['6_cach_doc']['ket_luan'].startswith('chua co bang chung'))
    finally:
        F3.collect, F3.OUT = real_collect, real_out

    from src.validation import exp4_v2_final as F4
    extra = {'proj_frac': 0.0, 'p_phys_excess_kWh_raw': 0.0, 'p_phys_excess_kWh_proj': 0.0, 'ovl_day': 0.0,
             'ovl_reserve_ratio': float('nan'), 'E_int_actual_kWh': 0.0}
    rec1 = F4.load_records(P4V2.EXP4_V1_REC, P4V2.REQUIRED_CONDITIONS)
    for r in rec1.values():
        r['per_day'] = [{**extra, **d} for d in r['per_day']]
    nom1 = F4.load_nominal(P4V2.EXP2_V1_REC)
    real4, out4 = F4.collect, F4.OUT
    try:
        F4.collect = lambda: (rec1, nom1, rec1, nom1, {'gia_lap': True, 'T1_pass': True, 'T2_pass': True,
                                                       'T2_n_pair': 0, 'git': []})
        F4.OUT = os.path.join(os.path.dirname(RESULTS_DIR), 'logs', '_check_exp4_v2_final.json')
        F4.main()
        o4 = json.load(open(F4.OUT, encoding='utf-8'))
        res['V13_exp4_v2_final_synthetic_zero_dR'] = all(
            abs(o4['3_delta_R'][C]['mean']) < 1e-12 for C in P4V2.FAMILY)
    finally:
        F4.collect, F4.OUT = real4, out4
        for f_ in ('_check_exp4_v2_final.json', '_check_exp3_v2_final.json'):
            fp_ = os.path.join(os.path.dirname(RESULTS_DIR), 'logs', f_)
            if os.path.exists(fp_):
                os.remove(fp_)

    row = P2.day_record([{**good, 'day': 7, 'eta_TES': float('nan'), 'flag': True,
                          'traj': [1, 2]}])[0]
    res['V8_C1_day_record_full'] = (set(good) <= set(row) and 'eta_TES' in row
                                    and 'traj' not in row and row['day'] == 7.0)

    p = subprocess.run([sys.executable, '-m', 'src.experiments.exp2_ablation',
                        '--pcrl-version', 'v2', '--timesteps', '100'],
                       cwd=os.path.dirname(RESULTS_DIR), capture_output=True, text=True,
                       timeout=600)
    res['V9_v2_real_run_must_match_protocol'] = (p.returncode != 0
                                                 and 'lech giao thuc' in (p.stderr + p.stdout))

    for k, v in res.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    ok = all(res.values())
    print('ALL_PASS' if ok else 'CO TEST TRUOT')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
