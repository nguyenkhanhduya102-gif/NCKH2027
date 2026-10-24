"""Cong 1 v3 — kiem bo uoc luong; de xuat 01, 02/02b/02c — HAU NGHIEM, xem."""
import argparse
import ast
import glob
import hashlib
import json
import os
import subprocess
import time

import numpy as np
from scipy.stats import chi2

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS, make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy
from src.estimation.estimator import OpenLoopModel, PhaseStateEstimator, nominal_from_env
from src.estimation.sensors import SensorSuite

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'estimator_tests.json')
OUT_DEV = os.path.join(ROOT, 'results', 'v3', 'dev', 'gate1_script_test.json')
RREP = os.path.join(ROOT, 'results', 'v3', 'offline', 'r_rep_calibration.json')

OFFICIAL_LOAD = 'hanoi'
N_DAYS = 365
SOC_PRIOR = 0.5
SOC_PLANT0 = 0.5
SENSOR_SEED = 0
EXCITATION_SEED = 0
CLASSES = ('A', 'B')
POLICIES = ('rulebased', 'excitation')
E4_RATIO = 0.9
S_FLOOR = {'SoC': 0.05, 'P_dis': 2.30, 'P_chg': 1.95}
E5_HOURS = (1, 3)
N_OUTAGE = 20
OUTAGE_SEED = 20261011
E5_SOC_ABS = 0.10
E5_REL = 1.5
E5_DELTA = 0.01
E5_WIN_FROM_H, E5_WIN_TO_H = 1, 2
E5_MIN_PASS = 19
CONV_TOL = 0.05
EARLY_H = 2
NIS_LEVEL = 0.95


def e4_pass(rmse_ukf, rmse_open, floor):
    thr = E4_RATIO * max(rmse_open, floor)
    return bool(rmse_ukf <= thr), float(thr)


def e5_window_ok(rmse_drop, rmse_clean):
    return bool(rmse_drop <= max(E5_REL * rmse_clean, rmse_clean + E5_DELTA))


def load_rrep():
    if not os.path.exists(RREP):
        raise SystemExit(f'TU CHOI: thieu {RREP} — chay python -m src.validation.v3_calibrate_rrep truoc')
    return np.asarray(json.load(open(RREP, encoding='utf-8'))['R_rep_degC2'], dtype=float)


def _git():
    def run(*a):
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'git_hash': run('rev-parse', '--short', 'HEAD'), 'src_dirty': bool(run('status', '--porcelain', '--', 'src'))}


def _protocol_fingerprint():
    d = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict))}
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    for f in sorted(glob.glob(os.path.join(ROOT, 'src', 'estimation', '*.py'))) + [RREP]:
        h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def make_estimator(nom, sens):
    R = sens.nominal_R_diag(0.0) + load_rrep()
    return PhaseStateEstimator(nom, sensor_nodes=tuple(sens.nodes), R_diag=R, cfg={'meas_model': 'interp'})


FORBIDDEN_IMPORTS = ('src.environment', 'src.agents', 'src.experiments', 'src.evaluate', 'stable_baselines3')
NOMINAL_ATTRS = {'pcm_volume', 'n_hx', 'pcm_nodes', 'material', 'cell_thickness', 'U_tank',
                 'tank_area_outer', 'pcm', 'T_amb', '_h_eff_nom', 'hx_area_scale', 'T_return', 'T_chiller', 'P_max'}


def leak_static():
    bad = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'src', 'estimation', '*.py'))):
        tree = ast.parse(open(f, encoding='utf-8').read())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else ','.join(a.name for a in node.names)
                if mod and any(mod.startswith(p) for p in FORBIDDEN_IMPORTS):
                    bad.append(f'{os.path.basename(f)}: import {mod}')
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == 'env':
                        if node.name != 'nominal_from_env':
                            bad.append(f'{os.path.basename(f)}:{node.name} doc env.{sub.attr}')
                        elif sub.attr not in NOMINAL_ATTRS:
                            bad.append(f'nominal_from_env doc env.{sub.attr} (ngoai danh sach trang)')
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Attribute) \
                            and sub.value.attr == 'pcm' and node.name == 'nominal_from_env' and sub.attr != 'T_amb':
                        bad.append(f'nominal_from_env doc env.pcm.{sub.attr}')
    return {'pass': not bad, 'vi_pham': bad}


class _Forbidden:
    def __init__(self, name):
        object.__setattr__(self, '_name', name)

    def __getattr__(self, k):
        raise RuntimeError(f'RO TRANG THAI PLANT: doc {self._name}.{k}')


def leak_runtime(load, n_steps=60):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=load))
    sens = SensorSuite(SENSOR_SEED)
    est = make_estimator(nominal_from_env(env), sens)
    pol = make_rulebased_policy()
    obs, info = env.reset(seed=1, options={'day': 1, 'SoC_init': SOC_PLANT0})
    est.reset(SOC_PRIOR)
    for _ in range(n_steps):
        a = float(np.clip(pol(env, obs, info), -1, 1))
        P, obs, info, _ = _step(env, a)
        y, Pm = sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P)
        real = env.pcm
        env.pcm = _Forbidden('pcm')
        try:
            est.step(y, Pm, env.dt)
            est.features()
        except RuntimeError as e:
            env.pcm = real
            return {'pass': False, 'loi': str(e)}
        env.pcm = real
    return {'pass': True, 'so_buoc': n_steps}


def _step(env, a):
    qc, qd = env.Q_charge_J, env.Q_discharge_J
    obs, _, term, trunc, info = env.step(np.array([a]))
    P = ((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0
    return P, obs, info, term or trunc


def _carry_plant(env, H, melting):
    pcm = env.pcm
    pcm.H = H.copy()
    pcm.hysteresis.melting[:] = melting
    Tc = pcm.hysteresis.center()
    pcm.phase_fraction = pcm._get_phase_fraction(pcm.H, Tc)
    pcm.T = pcm._H_to_T(pcm.H, Tc)


def _policy(name):
    return make_rulebased_policy() if name == 'rulebased' else excitation_policy(np.random.default_rng(EXCITATION_SEED))


def _truth(env):
    return (1 - float(np.mean(env.pcm.phase_fraction)), env.P_phys_max('discharge'), env.P_phys_max('charge'))


def outage_times(policy_name, L_hours, T, steps_day):
    rng = np.random.default_rng(np.random.SeedSequence([OUTAGE_SEED, POLICIES.index(policy_name), L_hours]))
    lo = steps_day
    hi = max(lo + 1, T - steps_day - (L_hours + E5_WIN_TO_H) * (steps_day // 24))
    return np.sort(rng.choice(np.arange(lo, hi), size=min(N_OUTAGE, hi - lo), replace=False))


def run_continuous(policy_name, cls, load, n_days):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=load))
    nom = nominal_from_env(env)
    sens = SensorSuite(SENSOR_SEED, {'pcm_class': cls})
    est, opn = make_estimator(nom, sens), OpenLoopModel(nom)
    est.reset(SOC_PRIOR)
    opn.reset(SOC_PRIOR)
    pol = _policy(policy_name)
    spd_day = env.max_steps
    T = n_days * spd_day
    keys = ('soc', 'pd', 'pc', 'soc_u', 'pd_u', 'pc_u', 'soc_o', 'pd_o', 'pc_o', 'd2', 'mineig', 'frac_lo', 'frac_hi',
            'lo_m', 'hi_m')
    rec = {k: np.full(T, np.nan) for k in keys}
    rec['finite'] = np.zeros(T, dtype=bool)
    rec['day'] = np.repeat(np.arange(n_days), spd_day)
    Y, PM = np.zeros((T, sens.nodes.size)), np.zeros(T)
    starts = set()
    for L in E5_HOURS:
        starts |= set(int(s) for s in outage_times(policy_name, L, T, spd_day))
    snaps, t = {}, 0
    for day in range(n_days):
        if day == 0:
            obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': SOC_PLANT0})
        else:
            H, mt = env.pcm.H.copy(), env.pcm.hysteresis.melting.copy()
            obs, info = env.reset(seed=day, options={'day': day})
            _carry_plant(env, H, mt)
            obs = env._get_obs()
        done = False
        while not done:
            if t in starts:
                snaps[t] = (est.ukf.x.copy(), est.ukf.S.copy(), est.model.melting.copy())
            a = float(np.clip(pol(env, obs, info), -1, 1))
            P, obs, info, done = _step(env, a)
            y, Pm = sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P)
            Y[t], PM[t] = y, Pm
            inn = est.step(y, Pm, env.dt)
            opn.step(None, Pm, env.dt)
            fu, fo = est.features(), opn.features()
            Pc = est.ukf.P()
            x = est.ukf.x
            hs, hl = est.model.band(est.model.center())
            fr = (est.H_hat() - hs) / (hl - hs)
            rec['soc'][t], rec['pd'][t], rec['pc'][t] = _truth(env)
            rec['soc_u'][t], rec['pd_u'][t], rec['pc_u'][t] = fu['SoC'], fu['P_phys_dis'], fu['P_phys_chg']
            rec['soc_o'][t], rec['pd_o'][t], rec['pc_o'][t] = fo['SoC'], fo['P_phys_dis'], fo['P_phys_chg']
            rec['d2'][t] = inn['d2']
            rec['finite'][t] = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(Pc)) and np.isfinite(inn['d2']))
            rec['mineig'][t] = float(np.min(np.linalg.eigvalsh(0.5 * (Pc + Pc.T)))) if rec['finite'][t] else np.nan
            rec['frac_lo'][t], rec['frac_hi'][t] = float(np.min(fr)), float(np.max(fr))
            rec['lo_m'][t], rec['hi_m'][t] = float(np.min(x - est.h_lo)), float(np.min(est.h_hi - x))
            t += 1
    return {'rec': rec, 'Y': Y, 'PM': PM, 'snaps': snaps, 'nom': nom, 'sens': sens, 'n_clip': est.n_clip,
            'n_fallback': est.ukf.n_fallback, 'steps_day': spd_day, 'dt': env.dt, 'm': int(sens.nodes.size)}


def run_vh(policy_name, cls, load, days):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=load))
    nom = nominal_from_env(env)
    sens = SensorSuite(SENSOR_SEED, {'pcm_class': cls})
    est, opn = make_estimator(nom, sens), OpenLoopModel(nom)
    pol = _policy(policy_name)
    spd = env.steps_per_hour
    R = {k: [] for k in ('soc', 'pd', 'pc', 'soc_u', 'pd_u', 'pc_u', 'soc_o', 'pd_o', 'pc_o', 'early')}
    t_conv, soc0s = [], []
    for day in days:
        obs, info = env.reset(seed=day, options={'day': day})
        soc0s.append(1 - float(np.mean(env.pcm.phase_fraction)))
        est.reset(SOC_PRIOR)
        opn.reset(SOC_PRIOR)
        done, j, err = False, 0, []
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            P, obs, info, done = _step(env, a)
            y, Pm = sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P)
            est.step(y, Pm, env.dt)
            opn.step(None, Pm, env.dt)
            fu, fo = est.features(), opn.features()
            s, pd, pc = _truth(env)
            for k, v in (('soc', s), ('pd', pd), ('pc', pc), ('soc_u', fu['SoC']), ('pd_u', fu['P_phys_dis']),
                         ('pc_u', fu['P_phys_chg']), ('soc_o', fo['SoC']), ('pd_o', fo['P_phys_dis']),
                         ('pc_o', fo['P_phys_chg']), ('early', j < EARLY_H * spd)):
                R[k].append(v)
            err.append(abs(fu['SoC'] - s))
            j += 1
        bad = np.nonzero(np.array(err) > CONV_TOL)[0]
        t_conv.append(0.0 if bad.size == 0 else ((bad[-1] + 1) / spd if bad[-1] + 1 < len(err) else float('inf')))
    return {k: np.array(v) for k, v in R.items()}, np.array(t_conv), soc0s


def _rmse(a, b, m=None):
    d = np.asarray(a) - np.asarray(b)
    return float(np.sqrt(np.mean((d if m is None else d[m]) ** 2)))


def _e4_block(r, gating):
    out = {}
    for q, (u, o, tr) in (('SoC', ('soc_u', 'soc_o', 'soc')), ('P_dis', ('pd_u', 'pd_o', 'pd')),
                          ('P_chg', ('pc_u', 'pc_o', 'pc'))):
        ru, ro = _rmse(r[u], r[tr]), _rmse(r[o], r[tr])
        ok, thr = e4_pass(ru, ro, S_FLOOR[q])
        out[q] = {'RMSE_UKF': ru, 'RMSE_ho': ro, 'ti_le': ru / max(ro, 1e-12), 'nguong': thr, 'dat': ok,
                  'bat_buoc': q in gating}
    out['pass'] = bool(all(out[q]['dat'] for q in gating))
    return out


def e5(run, policy_name):
    rec, Y, PM = run['rec'], run['Y'], run['PM']
    spd = run['steps_day'] // 24
    T = rec['soc'].size
    res = {}
    for L in E5_HOURS:
        cases = []
        for t0 in outage_times(policy_name, L, T, run['steps_day']):
            t0 = int(t0)
            est = make_estimator(run['nom'], run['sens'])
            x, S, mt = run['snaps'][t0]
            est.ukf.init(x, S)
            est.model.melting = mt.copy()
            n_out, n_tot = L * spd, (L + E5_WIN_TO_H) * spd
            soc_hat = np.full(n_tot, np.nan)
            finite = True
            for j in range(n_tot):
                t = t0 + j
                est.step(None if j < n_out else Y[t], PM[t], run['dt'])
                soc_hat[j] = est.features()['SoC']
                finite &= bool(np.all(np.isfinite(est.ukf.x)) and np.all(np.isfinite(est.ukf.S)))
            truth = rec['soc'][t0:t0 + n_tot]
            clean = rec['soc_u'][t0:t0 + n_tot]
            max_err = float(np.max(np.abs(soc_hat[:n_out] - truth[:n_out])))
            wins = []
            for k in range(E5_WIN_FROM_H * spd, E5_WIN_TO_H * spd + 1):
                end = n_out + k
                w = slice(end - spd, end)
                rd, rc = _rmse(soc_hat[w], truth[w]), _rmse(clean[w], truth[w])
                wins.append((rd, rc, e5_window_ok(rd, rc)))
            ok = any(w[2] for w in wins)
            best = min(wins, key=lambda w: w[0] - max(E5_REL * w[1], w[1] + E5_DELTA))
            cases.append({'t0': t0, 'huu_han': finite, 'sai_SoC_max_khi_mat_do': max_err, 'phuc_hoi': ok,
                          'cua_so_tot_nhat': {'RMSE_mat_do': best[0], 'RMSE_sach': best[1]}})
        n_ok = sum(c['phuc_hoi'] for c in cases)
        res[f'{L}h'] = {
            'pass': bool(all(c['huu_han'] for c in cases) and all(c['sai_SoC_max_khi_mat_do'] <= E5_SOC_ABS for c in cases)
                         and n_ok >= E5_MIN_PASS),
            'so_ca_phuc_hoi': f'{n_ok}/{len(cases)}',
            'sai_SoC_max_khi_mat_do_xau_nhat': float(max(c['sai_SoC_max_khi_mat_do'] for c in cases)),
            'ca_xau_nhat': max(cases, key=lambda c: (not c['phuc_hoi'], c['sai_SoC_max_khi_mat_do'])),
            'cac_ca': cases}
    res['pass'] = bool(all(res[f'{L}h']['pass'] for L in E5_HOURS))
    return res


def evaluate_continuous(run, policy_name):
    rec = run['rec']
    out = {'E1': {'pass': bool(rec['finite'].all()), 'so_lan_chieu_ve_mien': int(run['n_clip'])},
           'E2': {'pass': bool(np.nanmin(rec['lo_m']) >= -1e-12 and np.nanmin(rec['hi_m']) >= -1e-12),
                  'phan_pha_truoc_cat_min': float(np.nanmin(rec['frac_lo'])),
                  'phan_pha_truoc_cat_max': float(np.nanmax(rec['frac_hi']))},
           'E3': {'pass': bool(np.all(np.isfinite(rec['mineig'])) and np.nanmin(rec['mineig']) > 0),
                  'tri_rieng_min': float(np.nanmin(rec['mineig'])), 'so_lan_sua_cholesky': int(run['n_fallback'])},
           'E4_lien_tuc': _e4_block(rec, gating=('P_dis', 'P_chg')),
           'E5': e5(run, policy_name)}
    keep = ~np.isin(rec['day'], list(EVAL_DAYS) + list(SERVICE_TUNING_DAYS))
    out['E6'] = {'coverage': float(np.mean(rec['d2'][keep] <= chi2.ppf(NIS_LEVEL, run['m']))), 'mo_ta': True}
    return out


def evaluate_vh(r, t_conv, soc0s):
    out = _e4_block(r, gating=('SoC', 'P_dis', 'P_chg'))
    e = r['early'].astype(bool)
    out['mo_ta'] = {
        'RMSE_SoC_2h_dau': {'UKF': _rmse(r['soc_u'], r['soc'], e), 'ho': _rmse(r['soc_o'], r['soc'], e)},
        'RMSE_SoC_sau_2h': {'UKF': _rmse(r['soc_u'], r['soc'], ~e), 'ho': _rmse(r['soc_o'], r['soc'], ~e)},
        'thoi_gian_hoi_tu_h': {'nguong': CONV_TOL, 'trung_vi': float(np.median(t_conv)),
                               'p90': float(np.percentile(t_conv, 90)), 'lon_nhat': float(np.max(t_conv)),
                               'so_episode_khong_hoi_tu': int(np.sum(np.isinf(t_conv)))},
        'SoC_dau_episode': {'min': float(min(soc0s)), 'max': float(max(soc0s)), 'n': len(soc0s)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--load', default=OFFICIAL_LOAD)
    ap.add_argument('--days', type=int, default=N_DAYS)
    a = ap.parse_args()
    official = a.load == OFFICIAL_LOAD and a.days == N_DAYS
    g = _git()
    if official and g['src_dirty']:
        raise SystemExit('TU CHOI: ban chinh thuc can src/ sach (commit truoc)')
    if a.load == OFFICIAL_LOAD and not official:
        raise SystemExit('TU CHOI: tai Ha Noi chi chay CHINH THUC du 365 ngay (khong chay thu tren du lieu kiem)')
    t_start = time.time()
    res = {'protocol': 'GIAO_THUC_OFFLINE_V3 cong 1 + de xuat 01, 02/02b/02c (hau nghiem)', 'chinh_thuc': official,
           'load': a.load, 'n_days': a.days, 'fingerprint': _protocol_fingerprint(), **g}
    res['L0'] = {'tinh': leak_static(), 'chay': leak_runtime(a.load)}
    res['L0']['pass'] = bool(res['L0']['tinh']['pass'] and res['L0']['chay']['pass'])
    print('L0', res['L0']['pass'], res['L0']['tinh']['vi_pham'], flush=True)
    for cls in CLASSES:
        for pol in POLICIES:
            t0 = time.time()
            ev = evaluate_continuous(run_continuous(pol, cls, a.load, a.days), pol)
            r, tc, s0 = run_vh(pol, cls, a.load, list(range(a.days)))
            ev['E4_VH'] = evaluate_vh(r, tc, s0)
            res[f'{pol}_class{cls}'] = ev
            e4c, e4v = ev['E4_lien_tuc'], ev['E4_VH']
            print(f'[{pol} class {cls}] {time.time() - t0:.0f}s E1 {ev["E1"]["pass"]} E2 {ev["E2"]["pass"]} E3 {ev["E3"]["pass"]} '
                  f'| E4 lien tuc P {e4c["pass"]} (xa {e4c["P_dis"]["ti_le"]:.2f}, nap {e4c["P_chg"]["ti_le"]:.2f}; SoC chan doan '
                  f'{e4c["SoC"]["ti_le"]:.2f}) | E4-VH {e4v["pass"]} (SoC {e4v["SoC"]["ti_le"]:.2f}, xa {e4v["P_dis"]["ti_le"]:.2f}, '
                  f'nap {e4v["P_chg"]["ti_le"]:.2f}; hoi tu tv {e4v["mo_ta"]["thoi_gian_hoi_tu_h"]["trung_vi"]:.1f} h) '
                  f'| E5 {ev["E5"]["pass"]} ({ev["E5"]["1h"]["so_ca_phuc_hoi"]}, {ev["E5"]["3h"]["so_ca_phuc_hoi"]}) '
                  f'| NIS {ev["E6"]["coverage"]:.3f}', flush=True)
    keys = ('E1', 'E2', 'E3', 'E4_lien_tuc', 'E4_VH', 'E5')
    per = {cls: all(res[f'{p}_class{cls}'][k]['pass'] for p in POLICIES for k in keys) for cls in CLASSES}
    res['cong1_theo_muc'] = per
    res['cong1_pass'] = bool(all(per.values()) and res['L0']['pass'])
    cov = [res[f'{p}_classA']['E6']['coverage'] for p in POLICIES]
    res['hieu_chuan_B1'] = 'chi2_0.95' if all(0.90 <= c <= 0.99 for c in cov) else 'phan_vi_95_thuc_nghiem (tren Da Nang, cong 3b)'
    res['thoi_gian_s'] = round(time.time() - t_start)
    print('CONG 1:', 'DAT' if res['cong1_pass'] else 'TRUOT', per, '| B1:', res['hieu_chuan_B1'], flush=True)
    out = OUT if official else OUT_DEV
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp'
    json.dump(res, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, out)
    print('ghi', out)


if __name__ == '__main__':
    main()
