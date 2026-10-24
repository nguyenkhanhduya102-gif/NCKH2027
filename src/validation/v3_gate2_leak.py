"""Cong 2 v3 — duong du lieu bo dieu khien (quan sat + lan can) KHONG doc trang thai that."""
import ast
import inspect
import json
import os
import subprocess
import textwrap

import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment import pcm_env as PE
from src.environment.pcm_env import PCMStorageEnv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'leak_tests.json')
CTRL = ('_compute_raw_obs', '_guard_limits', '_projection_limits_est', 'projection_bounds', '_project_action',
        '_o1_sensor_features')
FORBID_FN = ('_projection_limits', 'P_phys_max', 'UA_hx')
SENSOR_ONLY = ('_projection_limits_est', '_o1_sensor_features', '_sensor_step', '_sensor_reset')
N_DAYS = 3


class _Boom:
    def __init__(self, name):
        object.__setattr__(self, '_n', name)

    def __getattr__(self, k):
        raise RuntimeError(f'RO: duong du lieu bo dieu khien doc {self._n}.{k}')

    def __call__(self, *a, **k):
        raise RuntimeError(f'RO: duong du lieu bo dieu khien goi {self._n}()')


def guard(env):
    depth = {'d': 0}
    for name in CTRL:
        orig = getattr(env, name)

        def wrap(*a, _orig=orig, **k):
            if depth['d'] == 0:
                real = env.pcm, {f: getattr(env, f) for f in FORBID_FN}, env.residual
                env.pcm = _Boom('pcm')
                for f in FORBID_FN:
                    setattr(env, f, _Boom(f))
                env.residual = _Boom('residual')
            depth['d'] += 1
            try:
                return _orig(*a, **k)
            finally:
                depth['d'] -= 1
                if depth['d'] == 0:
                    env.pcm = real[0]
                    for f, v in real[1].items():
                        setattr(env, f, v)
                    env.residual = real[2]
        setattr(env, name, wrap)


def l1(mode, inject=False):
    env = PCMStorageEnv(make_train_env_config(obs_sensor=mode, safety_projection=True, domain_randomization=True))
    if inject:
        orig = env._o1_sensor_features

        def leaky(f, _o=orig):
            _ = env.pcm.H
            return _o(f)
        env._o1_sensor_features = leaky
    guard(env)
    rng = np.random.default_rng(0)
    try:
        for d in range(N_DAYS):
            env.reset(seed=d, options={'day': 10 + d})
            done = False
            while not done:
                _o, _r, te, tr, _i = env.step(np.array([rng.uniform(-1, 1)]))
                done = te or tr
    except RuntimeError as e:
        return {'pass': False, 'loi': str(e)}
    return {'pass': True, 'so_ngay': N_DAYS}


def l2():
    bad = []
    src = textwrap.dedent(inspect.getsource(PE.PCMStorageEnv))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in SENSOR_ONLY:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute):
                    if sub.attr in ('H', 'phase_fraction') and isinstance(sub.value, ast.Attribute) and sub.value.attr == 'pcm':
                        bad.append(f'{node.name}: pcm.{sub.attr}')
                    if sub.attr in FORBID_FN + ('residual',) and isinstance(sub.value, ast.Name) and sub.value.id == 'self':
                        bad.append(f'{node.name}: self.{sub.attr}')
    return {'pass': not bad, 'vi_pham': bad}


def main():
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    res = {'git_hash': git, 'src_dirty': dirty, 'L1': {m: l1(m) for m in ('O0', 'O1a', 'O1b', 'O1c')}, 'L2': l2(),
           'L3': l1('O1a', inject=True)}
    res['L1_pass'] = all(v['pass'] for v in res['L1'].values())
    res['L3_pass'] = not res['L3']['pass']
    res['cong2_pass'] = bool(res['L1_pass'] and res['L2']['pass'] and res['L3_pass'])
    for m, v in res['L1'].items():
        print(f'  L1 {m}: {v}')
    print('  L2:', res['L2'])
    print('  L3 (phai bi bat):', res['L3'])
    print('CONG 2:', 'DAT' if res['cong2_pass'] else 'TRUOT')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
