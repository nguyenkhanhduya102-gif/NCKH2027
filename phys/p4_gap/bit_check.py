
import hashlib
import json
import os
import sys
import tempfile

ROOT_SRC = sys.argv[1]
OUT = sys.argv[2]
NEW = '--new' in sys.argv
sys.path.insert(0, ROOT_SRC)

import numpy as np
from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy

DAYS = (7, 141, 195)


def run(cfg, pol_name, days=DAYS, check_guard=False):
    env = PCMStorageEnv(cfg)
    pol = make_rulebased_policy() if pol_name == 'rulebased' else excitation_policy(np.random.default_rng(0))
    h = hashlib.sha256()
    bad = 0
    for d in days:
        obs, info = env.reset(seed=d, options={'day': d})
        h.update(np.asarray(obs, dtype=np.float64).tobytes())
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            tb = env.projection_bounds(env._projection_limits()) if check_guard else None
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            done = bool(term or trunc)
            h.update(np.asarray(obs, dtype=np.float64).tobytes())
            h.update(np.float64(r).tobytes())
            for k in ('unmet', 'cost', 'action'):
                if k in info:
                    h.update(np.float64(info[k]).tobytes())
            if check_guard:
                if not np.array_equal(np.asarray(tb, dtype=float), np.asarray(env.last_proj_bounds, dtype=float)):
                    bad += 1
        h.update(np.asarray(env.pcm.H, dtype=np.float64).tobytes())
        h.update(np.float64(env.v_raw).tobytes())
    return h.hexdigest(), bad


def base(**kw):
    load = kw.pop('load', 'hanoi')
    return make_train_env_config(domain_randomization=kw.pop('dr', False), safety_projection=True, load_scenario=load, **kw)


res = {}
res['A_mac_dinh_rulebased'] = run(base(), 'rulebased')[0]
res['A_mac_dinh_excitation'] = run(base(), 'excitation')[0]
res['A_mac_dinh_DR'] = run(base(dr=True), 'rulebased')[0]
res['B_cam_bien_O0'] = run(base(obs_sensor='O0', sensor_class='A'), 'rulebased')[0]
res['B_cam_bien_O1b'] = run(base(obs_sensor='O1b', sensor_class='A'), 'rulebased')[0]
res['B_cam_bien_O1b_excitation'] = run(base(obs_sensor='O1b', sensor_class='A'), 'excitation')[0]
res['B_oracle_O1a'] = run(base(obs_oracle='O1a'), 'rulebased')[0]
if NEW:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'diag.jsonl')
        res['C_diag_O1b'] = run(base(obs_sensor='O1b', sensor_class='A', diag_unmet=True, diag_unmet_path=p), 'rulebased')[0]
        n_diag = sum(1 for _ in open(p, encoding='utf-8')) if os.path.exists(p) else 0
        p0 = os.path.join(td, 'diag0.jsonl')
        res['C_diag_mac_dinh'] = run(base(diag_unmet=True, diag_unmet_path=p0), 'rulebased')[0]
        n_diag0 = sum(1 for _ in open(p0, encoding='utf-8')) if os.path.exists(p0) else 0
        p2 = os.path.join(td, 'diag_qt.jsonl')
        res['C_diag_qua_tai'] = run(base(obs_sensor='O1b', sensor_class='A', load='hanoi_overload_130', diag_unmet=True,
                                         diag_unmet_path=p2), 'rulebased')[0]
        n2 = sum(1 for _ in open(p2, encoding='utf-8')) if os.path.exists(p2) else 0
        res['C_dong_dau'] = json.loads(open(p2, encoding='utf-8').readline()) if n2 else None
    res['B_qua_tai_khong_diag'] = run(base(obs_sensor='O1b', sensor_class='A', load='hanoi_overload_130'), 'rulebased')[0]
    res['C_so_dong_diag'] = {'O1b': n_diag, 'mac_dinh': n_diag0, 'qua_tai_130': n2}
    _h, bad = run(base(obs_sensor='O1b', sensor_class='A', guard_source='true'), 'rulebased', check_guard=True)
    res['D_guard_that_so_buoc_lech'] = bad
    _h2, bad2 = run(base(obs_sensor='O1b', sensor_class='A'), 'rulebased', check_guard=True)
    res['D_doi_chung_bien_uoc_luong_so_buoc_lech'] = bad2
json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=1)
print(json.dumps(res, indent=1))
