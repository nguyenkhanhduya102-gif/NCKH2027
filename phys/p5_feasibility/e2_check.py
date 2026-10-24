
import json
import os
import sys

ROOT_SRC = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT_SRC, REPO]
for m in [m for m in sys.modules if m == 'src' or m.startswith('src.')]:
    del sys.modules[m]

import numpy as np
import src
from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import make_rulebased_policy

from phys.p3_sensors.estimate import interp_profile

assert os.path.dirname(os.path.dirname(os.path.abspath(src.__file__))) == ROOT_SRC, src.__file__
DAYS = (7, 141, 195)
Q = {'dis': 7.5, 'chg': 3.0}


def base(**kw):
    return make_train_env_config(domain_randomization=False, safety_projection=True, load_scenario='hanoi', obs_sensor='O0', sensor_class='A',
                                 plant_ua='p1_dir', step_log=True, guard_mode='sop', guard_q=Q, **kw)


def run(cfg, check_e2=False):
    env = PCMStorageEnv(cfg)
    pol = make_rulebased_policy()
    traj, bad, n = [], 0, 0
    for d in DAYS:
        obs, info = env.reset(seed=d, options={'day': d})
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            pre = None
            if check_e2:
                prof = interp_profile(env._sens_nodes, env._y_last)
                pre = float(np.mean(prof[:env.n_hx]))
            f_hat = float(env._est.features()['T_hx'])
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            done = bool(term or trunc)
            sl = env.last_step_log
            traj.append(sl['a_final'])
            n += 1
            t_ref = pre if check_e2 else f_hat
            exp = max(0.0, env._ua_guard['dis'] / 1000.0 * max(0.0, env._est.nom['T_return'] - t_ref) - Q['dis'])
            bad += int(abs(sl['T_hx_hat_guard'] - t_ref) > 1e-12 or abs(sl['Pbar_dis'] - exp) > 1e-9)
    return np.array(traj), bad, n


def raises(cfg):
    try:
        PCMStorageEnv(cfg)
        return False
    except ValueError:
        return True


chk = {}
chk['E1_guard_est_la'] = raises(base(guard_est='abc'))
c2 = base(guard_est='E2')
c2['guard_mode'] = 'oracle'
chk['E1_E2_khong_sop'] = raises(c2)
tr2, bad2, n2 = run(base(guard_est='E2'), check_e2=True)
chk['E2_Pbar_va_T_hx_guard_dung_moi_buoc'] = bad2 == 0 and n2 == 2160
tr1, bad1, n1 = run(base())
chk['E3_sop_E1_T_hx_guard_la_UKF'] = bad1 == 0 and n1 == 2160
chk['E3_E2_khac_E1'] = bool(not np.array_equal(tr1, tr2))
res = {'kiem': chk, 'tat_ca_dat': all(chk.values()), 'so_buoc_lech_E2': bad2, 'so_buoc_lech_E1': bad1,
       'so_buoc_lenh_khac_E1_E2': int(np.sum(tr1 != tr2))}
json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=1)
print(json.dumps(res, indent=1))
