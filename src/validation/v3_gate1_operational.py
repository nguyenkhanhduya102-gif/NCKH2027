"""Cong 1 v3 — phep kiem E4 o DIEU KIEN VAN HANH, tren du lieu PHAT TRIEN. CHAN DOAN, khong phai cong."""
import json
import os
import subprocess

import numpy as np
from scipy.stats import chi2

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy
from src.estimation.estimator import OpenLoopModel, PhaseStateEstimator, nominal_from_env
from src.estimation.sensors import SensorSuite
from src.validation.v3_calibrate_rrep import calibrate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'dev', 'gate1_operational.json')
DEV_LOAD = 'danang'
DAYS = list(range(150, 180))
SOC_PRIOR = 0.5
SENSOR_SEED, EXCITATION_SEED = 0, 0
PT_CLASS = 'A'
EARLY_H = 2
CONV_TOL = 0.05


def run(policy_name, R):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=DEV_LOAD))
    nom = nominal_from_env(env)
    sens = SensorSuite(SENSOR_SEED, {'pcm_class': PT_CLASS})
    est = PhaseStateEstimator(nom, sensor_nodes=tuple(sens.nodes), R_diag=R, cfg={'meas_model': 'interp'})
    opn = OpenLoopModel(nom)
    pol = make_rulebased_policy() if policy_name == 'rulebased' \
        else excitation_policy(np.random.default_rng(EXCITATION_SEED))
    rec = {k: [] for k in ('soc', 'soc_u', 'soc_o', 'pd', 'pc', 'pd_u', 'pc_u', 'pd_o', 'pc_o', 'd2', 'early', 'soc0')}
    t_conv_h = []
    spd = env.steps_per_hour
    for day in DAYS:
        obs, info = env.reset(seed=day, options={'day': day})
        soc0 = 1 - float(np.mean(env.pcm.phase_fraction))
        est.reset(SOC_PRIOR)
        opn.reset(SOC_PRIOR)
        done, j = False, 0
        err_ep = []
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            qc, qd = env.Q_charge_J, env.Q_discharge_J
            obs, _, term, trunc, info = env.step(np.array([a]))
            done = term or trunc
            P = ((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0
            y, Pm = sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P)
            inn = est.step(y, Pm, env.dt)
            opn.step(None, Pm, env.dt)
            fu, fo = est.features(), opn.features()
            rec['soc'].append(1 - float(np.mean(env.pcm.phase_fraction)))
            rec['pd'].append(env.P_phys_max('discharge')); rec['pc'].append(env.P_phys_max('charge'))
            rec['soc_u'].append(fu['SoC']); rec['pd_u'].append(fu['P_phys_dis']); rec['pc_u'].append(fu['P_phys_chg'])
            rec['soc_o'].append(fo['SoC']); rec['pd_o'].append(fo['P_phys_dis']); rec['pc_o'].append(fo['P_phys_chg'])
            rec['d2'].append(inn['d2'])
            rec['early'].append(j < EARLY_H * spd)
            rec['soc0'].append(soc0)
            err_ep.append(abs(fu['SoC'] - rec['soc'][-1]))
            j += 1
        bad = np.nonzero(np.array(err_ep) > CONV_TOL)[0]
        t_conv_h.append(0.0 if bad.size == 0 else ((bad[-1] + 1) / spd if bad[-1] + 1 < len(err_ep) else float('inf')))
    r = {k: np.array(v) for k, v in rec.items()}

    def rmse(a, b, m=None):
        d = (a - b) if m is None else (a - b)[m]
        return float(np.sqrt(np.mean(d ** 2)))

    Pt = np.stack([r['pd'], r['pc']])
    Pu, Po = np.stack([r['pd_u'], r['pc_u']]), np.stack([r['pd_o'], r['pc_o']])
    e = r['early']
    out = {'RMSE_SoC_ukf': rmse(r['soc_u'], r['soc']), 'RMSE_SoC_ho': rmse(r['soc_o'], r['soc']),
           'RMSE_Pphys_ukf': rmse(Pu, Pt), 'RMSE_Pphys_ho': rmse(Po, Pt),
           'RMSE_SoC_2h_dau_ukf': rmse(r['soc_u'], r['soc'], e), 'RMSE_SoC_2h_dau_ho': rmse(r['soc_o'], r['soc'], e),
           'RMSE_SoC_sau_2h_ukf': rmse(r['soc_u'], r['soc'], ~e), 'RMSE_SoC_sau_2h_ho': rmse(r['soc_o'], r['soc'], ~e),
           'E6_coverage': float(np.mean(r['d2'] <= chi2.ppf(0.95, sens.nodes.size))),
           'SoC_dau_episode': sorted(set(np.round(r['soc0'], 3).tolist())),
           'thoi_gian_hoi_tu_h': {'nguong_sai_SoC': CONV_TOL, 'trung_vi': float(np.median(t_conv_h)),
                                  'p90': float(np.percentile(t_conv_h, 90)), 'lon_nhat': float(np.max(t_conv_h)),
                                  'so_episode_khong_hoi_tu': int(np.sum(np.isinf(t_conv_h))), 'tung_episode': t_conv_h}}
    out['ti_le_SoC'] = out['RMSE_SoC_ukf'] / out['RMSE_SoC_ho']
    out['ti_le_Pphys'] = out['RMSE_Pphys_ukf'] / out['RMSE_Pphys_ho']
    out['E4_dat_dieu_kien_van_hanh'] = bool(out['ti_le_SoC'] <= 0.9 and out['ti_le_Pphys'] <= 0.9)
    return out


def main():
    sens = SensorSuite(SENSOR_SEED, {'pcm_class': PT_CLASS})
    r_rep, _ = calibrate('hcm', 'interp')
    R = sens.nominal_R_diag(0.0) + r_rep
    res = {'du_lieu': f'{DEV_LOAD} ngay {DAYS[0]}-{DAYS[-1]}, reset moi ngay', 'cau_hinh': 'bias- rrep+ interp',
           'git_hash': subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                                      text=True).stdout.strip()}
    for pol in ('rulebased', 'excitation'):
        o = run(pol, R)
        res[pol] = o
        print(f"[{pol}] SoC ukf {o['RMSE_SoC_ukf']:.4f} ho {o['RMSE_SoC_ho']:.4f} ti {o['ti_le_SoC']:.2f} | "
              f"Pphys ukf {o['RMSE_Pphys_ukf']:.1f} ho {o['RMSE_Pphys_ho']:.1f} ti {o['ti_le_Pphys']:.2f} | "
              f"2h dau SoC ukf {o['RMSE_SoC_2h_dau_ukf']:.3f} ho {o['RMSE_SoC_2h_dau_ho']:.3f} | "
              f"sau 2h ukf {o['RMSE_SoC_sau_2h_ukf']:.3f} ho {o['RMSE_SoC_sau_2h_ho']:.3f} | NIS {o['E6_coverage']:.2f} | "
              f"hoi tu h: tv {o['thoi_gian_hoi_tu_h']['trung_vi']:.2f} p90 {o['thoi_gian_hoi_tu_h']['p90']:.2f} "
              f"max {o['thoi_gian_hoi_tu_h']['lon_nhat']:.2f} khong {o['thoi_gian_hoi_tu_h']['so_episode_khong_hoi_tu']} | "
              f"E4 {'DAT' if o['E4_dat_dieu_kien_van_hanh'] else 'truot'}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ghi', OUT)


if __name__ == '__main__':
    main()
