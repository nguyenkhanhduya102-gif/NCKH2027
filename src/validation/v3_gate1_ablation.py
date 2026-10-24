"""Cong 1 v3 — thi nghiem TACH THANH PHAN tren du lieu PHAT TRIEN. CHI CHAN DOAN, khong phai cong."""
import itertools
import json
import os
import subprocess
import time

import numpy as np
from scipy.stats import chi2

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import make_rulebased_policy
from src.experiments.exp1_residual import classify, excitation_policy
from src.estimation.estimator import OpenLoopModel, PhaseStateEstimator, nominal_from_env
from src.estimation.sensors import SensorSuite
from src.validation.v3_calibrate_rrep import calibrate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'dev', 'gate1_ablation.json')
DEV_LOAD = 'danang'
DAY0, N_DAYS = 150, 10
SOC_PRIOR = SOC_PLANT0 = 0.5
SENSOR_SEED, EXCITATION_SEED = 0, 0
PT_CLASS = 'A'
CONFIGS = [dict(bias=b, rrep=r, meas=m) for b, r, m in itertools.product((False, True), (False, True), ('block', 'interp'))]


def cfg_name(c):
    return f"bias{'+' if c['bias'] else '-'} rrep{'+' if c['rrep'] else '-'} {c['meas']}"


def make_estimators(nom, sens, rrep_by_meas):
    ests = []
    for c in CONFIGS:
        R = sens.nominal_R_random() if c['bias'] else sens.nominal_R_diag(0.0)
        if c['rrep']:
            R = R + rrep_by_meas[c['meas']]
        e = PhaseStateEstimator(nom, sensor_nodes=tuple(sens.nodes), R_diag=R,
                                bias_std=sens.nominal_bias_std(0.0) if c['bias'] else None,
                                cfg={'meas_model': c['meas']})
        e.reset(SOC_PRIOR)
        ests.append(e)
    return ests


def run(policy_name, rrep_by_meas):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=DEV_LOAD))
    nom = nominal_from_env(env)
    sens = SensorSuite(SENSOR_SEED, {'pcm_class': PT_CLASS})
    ests = make_estimators(nom, sens, rrep_by_meas)
    opn = OpenLoopModel(nom)
    opn.reset(SOC_PRIOR)
    pol = make_rulebased_policy() if policy_name == 'rulebased' \
        else excitation_policy(np.random.default_rng(EXCITATION_SEED))
    K = len(CONFIGS)
    rows = {'soc': [], 'pd': [], 'pc': [], 'cls': [], 'soc_o': [], 'pd_o': [], 'pc_o': []}
    per = {k: {'soc': [], 'pd': [], 'pc': [], 'd2': [], 'mineig': [], 'finite': [], 'corr_max': []}
           for k in range(K)}
    for day in range(DAY0, DAY0 + N_DAYS):
        if day == DAY0:
            obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': SOC_PLANT0})
        else:
            H, mt = env.pcm.H.copy(), env.pcm.hysteresis.melting.copy()
            obs, info = env.reset(seed=day, options={'day': day})
            pcm = env.pcm
            pcm.H = H
            pcm.hysteresis.melting[:] = mt
            Tc = pcm.hysteresis.center()
            pcm.phase_fraction = pcm._get_phase_fraction(H, Tc)
            pcm.T = pcm._H_to_T(H, Tc)
            obs = env._get_obs()
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            qc, qd = env.Q_charge_J, env.Q_discharge_J
            obs, _, term, trunc, info = env.step(np.array([a]))
            done = term or trunc
            P = ((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0
            y, Pm = sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P)
            rows['soc'].append(1 - float(np.mean(env.pcm.phase_fraction)))
            rows['pd'].append(env.P_phys_max('discharge'))
            rows['pc'].append(env.P_phys_max('charge'))
            rows['cls'].append(classify(env.pcm.phase_fraction))
            opn.step(None, Pm, env.dt)
            fo = opn.features()
            rows['soc_o'].append(fo['SoC']); rows['pd_o'].append(fo['P_phys_dis']); rows['pc_o'].append(fo['P_phys_chg'])
            for k, e in enumerate(ests):
                inn = e.step(y, Pm, env.dt)
                f = e.features()
                Pc = e.ukf.P()
                per[k]['soc'].append(f['SoC']); per[k]['pd'].append(f['P_phys_dis']); per[k]['pc'].append(f['P_phys_chg'])
                per[k]['d2'].append(inn['d2'])
                ok = bool(np.all(np.isfinite(Pc)) and np.all(np.isfinite(e.ukf.x)))
                per[k]['finite'].append(ok)
                per[k]['mineig'].append(float(np.min(np.linalg.eigvalsh(0.5 * (Pc + Pc.T)))) if ok else np.nan)
                if e.n_b and ok:
                    sd = np.sqrt(np.diag(Pc))
                    C = Pc / np.outer(sd, sd)
                    per[k]['corr_max'].append(float(np.max(np.abs(C[:e.n_h, e.n_h:]))))
    truth = {k: np.array(v) for k, v in rows.items() if k != 'cls'}
    cls = np.array(rows['cls'])
    thr = chi2.ppf(0.95, sens.nodes.size)
    bias_true = (sens.u_T * sens.nominal_bias_std(0.0) * np.sqrt(3.0)).tolist()

    def rmse(a, b, m=None):
        d = np.asarray(a) - np.asarray(b)
        return float(np.sqrt(np.mean((d if m is None else d[m]) ** 2))) if (m is None or m.any()) else None

    Pt = np.stack([truth['pd'], truth['pc']])
    rs_o = rmse(truth['soc_o'], truth['soc'])
    rp_o = rmse(np.stack([truth['pd_o'], truth['pc_o']]), Pt)
    out = {'mo_hinh_ho': {'RMSE_SoC': rs_o, 'RMSE_Pphys_kW': rp_o,
                          'RMSE_SoC_theo_pha': {c: rmse(truth['soc_o'], truth['soc'], cls == c)
                                                for c in ('solid', 'front', 'liquid')}},
           'ti_le_buoc_theo_pha': {c: float(np.mean(cls == c)) for c in ('solid', 'front', 'liquid')},
           'bias_that_degC': bias_true, 'cau_hinh': {}}
    for k, c in enumerate(CONFIGS):
        p = {kk: np.array(v) for kk, v in per[k].items()}
        rs = rmse(p['soc'], truth['soc'])
        rp = rmse(np.stack([p['pd'], p['pc']]), Pt)
        d = {'E1_huu_han': bool(p['finite'].all()),
             'E3_tri_rieng_min': float(np.nanmin(p['mineig'])),
             'RMSE_SoC': rs, 'ti_le_SoC': rs / rs_o, 'RMSE_Pphys_kW': rp, 'ti_le_Pphys': rp / rp_o,
             'E4_dat': bool(rs <= 0.9 * rs_o and rp <= 0.9 * rp_o),
             'RMSE_SoC_theo_pha': {cc: rmse(p['soc'], truth['soc'], cls == cc) for cc in ('solid', 'front', 'liquid')},
             'sai_SoC_trung_binh_co_dau': float(np.mean(p['soc'] - truth['soc'])),
             'E6_coverage': float(np.mean(p['d2'] <= thr))}
        if c['bias']:
            d['tuong_quan_bias_enthalpy_max_tb'] = float(np.mean(p['corr_max']))
            d['bias_uoc_luong_cuoi'] = ests[k].bias_hat().tolist()
            d['sai_bias_cuoi_degC'] = (np.array(d['bias_uoc_luong_cuoi']) - np.array(bias_true)).tolist()
            d['do_lech_chuan_bias_hau_nghiem'] = np.sqrt(np.diag(ests[k].ukf.P())[ests[k].n_h:]).tolist()
        out['cau_hinh'][cfg_name(c)] = d
    return out


def main():
    t0 = time.time()
    rrep = {}
    cal = {}
    for load in ('hcm', DEV_LOAD):
        for meas in ('block', 'interp'):
            r, _ = calibrate(load, meas)
            cal[f'{load}_{meas}'] = np.sqrt(r).tolist()
            if load == 'hcm':
                rrep[meas] = r
    print('R_rep RMS (degC) theo tai/mo hinh do:')
    for k, v in cal.items():
        print(f'  {k:16s}', np.round(v, 3))
    res = {'du_lieu': f'{DEV_LOAD} ngay {DAY0}-{DAY0 + N_DAYS - 1}', 'class': PT_CLASS,
           'R_rep_rms_degC': cal,
           'git_hash': subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                                      text=True).stdout.strip()}
    for pol in ('rulebased', 'excitation'):
        r = run(pol, rrep)
        res[pol] = r
        print(f'\n[{pol}] mo hinh ho: RMSE SoC {r["mo_hinh_ho"]["RMSE_SoC"]:.4f}, Pphys {r["mo_hinh_ho"]["RMSE_Pphys_kW"]:.1f} kW;'
              f' ti le buoc theo pha {r["ti_le_buoc_theo_pha"]}')
        print(f'  {"cau hinh":24s} {"SoC":>7s} {"tiSoC":>6s} {"tiPph":>6s} {"E4":>3s} {"NIS":>5s} {"SoC front":>9s} {"lech":>7s} {"corr":>5s}')
        for name, d in r['cau_hinh'].items():
            fr = d['RMSE_SoC_theo_pha']['front']
            print(f'  {name:24s} {d["RMSE_SoC"]:7.4f} {d["ti_le_SoC"]:6.2f} {d["ti_le_Pphys"]:6.2f} '
                  f'{"Y" if d["E4_dat"] else "-":>3s} {d["E6_coverage"]:5.2f} '
                  f'{(fr if fr is not None else float("nan")):9.4f} {d["sai_SoC_trung_binh_co_dau"]:+7.4f} '
                  f'{d.get("tuong_quan_bias_enthalpy_max_tb", float("nan")):5.2f}')
    res['thoi_gian_s'] = round(time.time() - t0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print('\nghi', OUT, f'({res["thoi_gian_s"]} s)')


if __name__ == '__main__':
    main()
