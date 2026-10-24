"""Nghiem thu PCRL v2 — bon unit test cua."""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, 'results', 'pcrl_v2')
BASELINE = os.path.join(OUT_DIR, 'phys_fingerprint_v1.json')

TOL_REWARD = 1e-9
FP_DAYS = [7, 141, 163, 172, 195, 233]
FP_KEYS = ('total_cost_adj', 'unmet_kWh', 'tes_violations', 'soc_out_of_bounds',
           'physics_violations', 'comfort_degree_hours', 'peak_grid', 'eta_TES')
SHORT = dict(timesteps=3000, learning_starts=500, buffer_size=20000)


def _h(arr):
    return hashlib.sha256(np.asarray(arr, dtype=np.float64).tobytes()).hexdigest()[:16]


def physics_fingerprint():
    from src.evaluate import make_env, run_episode, make_rulebased_policy

    def random_policy(seed):
        rng = np.random.default_rng(seed)
        return lambda env, obs, info: float(rng.uniform(-1, 1))

    def run(act_factory, safety):
        out = {}
        for d in FP_DAYS:
            env = make_env(safety=safety)
            H_sum, T_abs, rewards = [], [], []
            orig_step = env.step

            def step(a, _s=orig_step):
                o, r, te, tr, i = _s(a)
                H_sum.append(float(np.sum(env.pcm.H)))
                T_abs.append(float(np.sum(np.abs(env.pcm.T))))
                rewards.append(r)
                return o, r, te, tr, i
            env.step = step
            _, m = run_episode(env, d, act_factory())
            out[str(d)] = {
                **{k: repr(float(m[k])) for k in FP_KEYS if k in m},
                'sum_H': repr(float(np.sum(H_sum))), 'sum_absT': repr(float(np.sum(T_abs))),
                'h_H': _h(H_sum), 'h_T': _h(T_abs), 'h_reward': _h(rewards),
                'h_action': _h(env.action_history), 'h_a_soc': _h(env.a_soc_history),
                'h_SoC': _h(env.SoC_history), 'h_cost': _h(env.cost_history),
            }
        return out

    return {
        'rulebased_noproj': run(make_rulebased_policy, False),
        'rulebased_proj': run(make_rulebased_policy, True),
        'random_proj': run(lambda: random_policy(0), True),
        'random_noproj': run(lambda: random_policy(1), False),
    }


def test3_physics():
    with open(BASELINE, 'r', encoding='utf-8') as f:
        base = json.load(f)
    now = physics_fingerprint()
    diffs = [(pol, d, k, base[pol][d][k], now[pol][d][k])
             for pol in base for d in base[pol] for k in base[pol][d]
             if base[pol][d][k] != now[pol][d][k]]
    return {'pass': not diffs, 'n_compared': sum(len(base[p][d]) for p in base for d in base[p]),
            'diffs': diffs[:20]}


def _train_env(physics_weight, projection, record):
    from src.agents.env_config import make_train_env_config
    from src.environment.pcm_env import PCMStorageEnv
    cfg = make_train_env_config(physics_weight=physics_weight, safety_projection=projection,
                                domain_randomization=True)
    cfg['record_penalty_raw'] = record
    return PCMStorageEnv(config=cfg)


def test1a_env_linearity(n_steps=120, lams=(0.0, 0.05, 0.1, 0.37)):
    """Env tai lambda' tra dung r_base - lambda' * penalty_raw (tinh o lambda khac)."""
    env = _train_env(0.1, True, True)
    ref = _train_env(0.1, True, False)
    env.reset(seed=11)
    ref.reset(seed=11)
    rng = np.random.default_rng(3)
    worst, worst_v1, n_pen = 0.0, 0.0, 0
    for _ in range(n_steps):
        a = np.array([rng.uniform(-1, 1)])
        clones = {}
        for lam in lams:
            c = copy.deepcopy(env)
            c.set_physics_weight(lam)
            clones[lam] = c
        _, r, _, _, info = env.step(a)
        _, r_ref, _, _, _ = ref.step(a)
        worst_v1 = max(worst_v1, abs(r - r_ref))
        n_pen += info['penalty_raw'] > 0
        for lam, c in clones.items():
            _, r_l, _, _, _ = c.step(a)
            worst = max(worst, abs(r_l - (info['r_base'] - lam * info['penalty_raw'])))
    return {'pass': worst < TOL_REWARD and worst_v1 == 0.0 and n_pen > 0,
            'max_abs_err': worst, 'record_vs_v1_reward_max_abs': worst_v1,
            'steps_with_penalty': int(n_pen), 'n_steps': n_steps, 'lams': list(lams)}


def test2b_bounds_are_projection(n_states=700, n_actions=41):
    """[a_lo, a_hi] trong info dung LA phep chieu: _project_action(a) == clip(a, a_lo, a_hi)."""
    env = _train_env(0.0, True, False)
    env.reset(seed=5)
    worst, n_active, n_states_active = 0.0, 0, 0
    grid = np.linspace(-1, 1, n_actions)
    for t in range(n_states):
        lo, hi = env.projection_bounds()
        n_states_active += (lo > -1.0) or (hi < 1.0)
        for a in grid:
            p = env._project_action(float(a), None)
            worst = max(worst, abs(p - float(np.clip(a, lo, hi))))
            n_active += p != a
        _, _, term, _, _ = env.step(np.array([1.0 if (t // 180) % 2 == 0 else -1.0]))
        if term:
            env.reset(seed=t)
    return {'pass': worst == 0.0 and n_active > 0, 'max_abs_err': worst,
            'n_projected': int(n_active), 'n_total': n_states * n_actions,
            'states_with_active_bound': int(n_states_active), 'n_states': n_states}


def _short_train(version, physics_weight, projection, seed, tap, env_overrides=None):
    """Huan luyen ngan; `tap` = True -> buffer ghi them reward float64 + lambda cua env o tung buoc."""
    import src.agents.pcrl_agent as pa
    from src.agents.pcrl_v2 import PCRLReplayBuffer
    from src.environment.pcm_env import PCMStorageEnv

    class TapEnv(PCMStorageEnv):
        def step(self, action):
            o, r, te, tr, info = super().step(action)
            info['_reward64'] = r
            info['_lam_env'] = self.physics_weight
            return o, r, te, tr, info

    class TapBuffer(PCRLReplayBuffer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            shape = (self.buffer_size, self.n_envs)
            self.t_reward64 = np.full(shape, np.nan)
            self.t_lam = np.full(shape, np.nan)
            self.t_a_soc = np.full(shape, np.nan)
            self.t_a_raw = np.full(shape, np.nan)
            self.t_a_eff = np.full(shape, np.nan)

        def add(self, obs, next_obs, action, reward, done, infos):
            for e, i in enumerate(infos):
                self.t_reward64[self.pos, e] = i['_reward64']
                self.t_lam[self.pos, e] = i['_lam_env']
                self.t_a_soc[self.pos, e] = i['a_soc']
                self.t_a_raw[self.pos, e] = i['a_raw']
                self.t_a_eff[self.pos, e] = i['a_effective']
            super().add(obs, next_obs, action, reward, done, infos)

    saved = (pa.PCMStorageEnv, pa.PCRLReplayBuffer)
    if tap:
        pa.PCMStorageEnv, pa.PCRLReplayBuffer = TapEnv, TapBuffer
    try:
        agent = pa.PCRLAgent(algorithm='SAC', physics_weight=physics_weight,
                             safety_projection=projection, w_ls=0.0, version=version,
                             env_overrides=env_overrides,
                             learning_starts=SHORT['learning_starts'],
                             buffer_size=SHORT['buffer_size'], verbose=0)
        d = tempfile.mkdtemp(prefix='pcrl_v2_check_')
        agent.train(total_timesteps=SHORT['timesteps'], n_envs=4, eval_freq=0, seed=seed,
                    log_dir=d, model_save_path=os.path.join(d, 'model'), progress_bar=False)
    finally:
        pa.PCMStorageEnv, pa.PCRLReplayBuffer = saved
    return agent, d


def test1b_2_buffer():
    """T1 (buffer) + T2 tren o pcrl_full v2 sau mot lan huan luyen ngan."""
    agent, d = _short_train('v2', 0.1, True, seed=0, tap=True, env_overrides={'soc_init': 0.06})
    buf = agent.model.replay_buffer
    n = buf.buffer_size if buf.full else buf.pos
    P, E = np.meshgrid(np.arange(n), np.arange(buf.n_envs), indexing='ij')
    P, E = P.ravel(), E.ravel()

    lam_t = buf.t_lam[P, E]
    r_re = buf.r_base[P, E] - lam_t * buf.penalty_raw[P, E]
    err_t1 = float(np.max(np.abs(r_re - buf.t_reward64[P, E])))
    lam_now = buf.current_lambda()
    np.random.seed(123)
    inds = np.random.randint(0, n, size=2048)
    np.random.seed(7)
    s = buf._get_samples(inds, env=None)
    np.random.seed(7)
    e_idx = np.random.randint(0, buf.n_envs, size=len(inds))
    expect = (buf.r_base[inds, e_idx] - lam_now * buf.penalty_raw[inds, e_idx]).astype(np.float32)
    err_sample = float(np.max(np.abs(s.rewards.numpy().ravel() - expect)))
    warm = lam_t == 0.0
    t1 = {'pass': err_t1 < TOL_REWARD and err_sample == 0.0 and lam_now == agent.physics_weight
                  and np.any(buf.penalty_raw[P, E][warm] > 0),
          'max_abs_err_vs_env_reward': err_t1, 'sample_vs_formula_max_abs': err_sample,
          'lam_now': lam_now, 'lam_levels_seen': int(len(np.unique(lam_t))),
          'warmup_transitions': int(warm.sum()),
          'warmup_with_penalty_raw_gt0': int((buf.penalty_raw[P, E][warm] > 0).sum()),
          'n_transitions': int(len(P))}

    a_buf = buf.actions[P, E, 0]
    a_soc = buf.t_a_soc[P, E].astype(np.float32)
    exact = bool(np.array_equal(a_buf, a_soc))
    lo, hi = buf.a_lo[P, E], buf.a_hi[P, E]
    in_box = bool(np.all((a_buf >= lo) & (a_buf <= hi)))
    proj = np.abs(buf.t_a_raw[P, E] - buf.t_a_soc[P, E]) > 1e-9
    sup = np.abs(buf.t_a_eff[P, E] - buf.t_a_soc[P, E]) > 1e-9
    s_bounds = (s.a_lo.numpy().ravel(), s.a_hi.numpy().ravel())
    bounds_ok = bool(np.array_equal(s_bounds[0], buf.a_lo[inds, e_idx])
                     and np.array_equal(s_bounds[1], buf.a_hi[inds, e_idx]))
    t2 = {'pass': exact and in_box and bounds_ok and proj.any(),
          'exact_match': exact, 'actions_inside_bounds': in_box, 'sample_bounds_match': bounds_ok,
          'frac_projected': float(proj.mean()), 'frac_supervisor_changed': float(sup.mean()),
          'label': 'a_soc (sau chieu, truoc supervisor) — cho phan bien chot'}

    from src.evaluate import load_sb3
    model, vn = load_sb3('SAC', os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl'))
    t2['checkpoint_loads_via_evaluate'] = model is not None and vn is not None
    t2['pass'] = t2['pass'] and t2['checkpoint_loads_via_evaluate']

    nxt_ok, n_pairs = True, 0
    for e in range(buf.n_envs):
        same = buf.dones[:n - 1, e] == 0
        n_pairs += int(same.sum())
        nxt_ok &= bool(np.array_equal(buf.a_lo_next[:n - 1, e][same], buf.a_lo[1:n, e][same])
                       and np.array_equal(buf.a_hi_next[:n - 1, e][same], buf.a_hi[1:n, e][same]))
    t2['next_bounds_equal_bounds_at_t_plus_1'] = nxt_ok
    t2['n_consecutive_pairs'] = n_pairs
    t2['pass'] = t2['pass'] and nxt_ok
    return t1, t2, agent


def test5_projection_in_train(agent, n_updates=20, batch_size=256):
    """Do THAT duong di trong PCRLSAC.train: chan hai ham chieu va kiem dau vao/ra + gradient."""
    import torch as th
    import src.agents.pcrl_v2 as v2

    a_raw = th.tensor([[0.8], [-0.9], [0.3], [-0.05]], requires_grad=True)
    lo = th.tensor([[-1.0], [-0.2], [-1.0], [0.0]])
    hi = th.tensor([[0.1], [1.0], [1.0], [0.4]])
    a_q = v2.project_straight_through(a_raw, lo, hi)
    fwd_exact = bool(th.equal(a_q.detach(), th.clamp(a_raw.detach(), lo, hi)))
    (a_q * th.tensor([[1.0], [2.0], [3.0], [4.0]])).sum().backward()
    grad_st = a_raw.grad.clone().ravel().tolist()
    a2 = a_raw.detach().clone().requires_grad_(True)
    (th.clamp(a2, lo, hi) * th.tensor([[1.0], [2.0], [3.0], [4.0]])).sum().backward()
    grad_clamp = a2.grad.ravel().tolist()
    unit = {'forward_exact': fwd_exact, 'grad_straight_through': grad_st,
            'grad_plain_clamp': grad_clamp,
            'pass': fwd_exact and all(g != 0 for g in grad_st)
                    and grad_clamp[0] == 0 and grad_clamp[1] == 0 and grad_clamp[3] == 0}

    log = {'actor': [], 'target': []}
    orig_st, orig_tg = v2.project_straight_through, v2.project_target

    def spy_st(a_raw, a_lo, a_hi):
        out = orig_st(a_raw, a_lo, a_hi)
        rec = {'a_raw': a_raw.detach().clone(), 'lo': a_lo.clone(), 'hi': a_hi.clone(),
               'out': out.detach().clone(), 'grad': None}
        def hook(g, rec=rec):
            rec['grad'] = g.detach().clone()
        a_raw.register_hook(hook)
        log['actor'].append(rec)
        return out

    def spy_tg(a_next, lo_n, hi_n):
        out = orig_tg(a_next, lo_n, hi_n)
        log['target'].append({'a': a_next.clone(), 'lo': lo_n.clone(), 'hi': hi_n.clone(),
                              'out': out.clone()})
        return out

    v2.project_straight_through, v2.project_target = spy_st, spy_tg
    try:
        agent.model.train(gradient_steps=n_updates, batch_size=batch_size)
    finally:
        v2.project_straight_through, v2.project_target = orig_st, orig_tg

    out_rows = fwd_ok = grad_ok = 0
    for r in log['actor']:
        outside = ((r['a_raw'] < r['lo']) | (r['a_raw'] > r['hi'])).ravel()
        out_rows += int(outside.sum())
        fwd_ok += int(th.equal(r['out'], th.clamp(r['a_raw'], r['lo'], r['hi'])))
        if r['grad'] is not None:
            grad_ok += int(bool(th.all(r['grad'].ravel()[outside] != 0)))
    tg_in = tg_clipped = 0
    for r in log['target']:
        tg_in += int(bool(th.all((r['out'] >= r['lo']) & (r['out'] <= r['hi']))))
        tg_clipped += int(((r['a'] < r['lo']) | (r['a'] > r['hi'])).sum())
    k = len(log['actor'])
    path = {'n_updates': n_updates, 'actor_calls': k, 'target_calls': len(log['target']),
            'actor_rows_outside_bounds': out_rows, 'actor_forward_equals_clamp': f'{fwd_ok}/{k}',
            'actor_grad_nonzero_on_outside_rows': f'{grad_ok}/{k}',
            'target_inside_next_bounds': f'{tg_in}/{len(log["target"])}',
            'target_rows_clipped': tg_clipped}
    path['pass'] = (k == n_updates and len(log['target']) == n_updates and out_rows > 0
                    and fwd_ok == k and grad_ok == k and tg_in == n_updates and tg_clipped > 0)
    return {'pass': unit['pass'] and path['pass'], 'unit': unit, 'train_path': path}


def _params_hash(model):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def test4_inert_equals_v1():
    hashes, bufs = {}, {}
    for tag, ver in (('v1_a', 'v1'), ('v1_b', 'v1'), ('v2', 'v2')):
        agent, _ = _short_train(ver, 0.0, False, seed=4, tap=False)
        hashes[tag] = _params_hash(agent.model)
        b = agent.model.replay_buffer
        bufs[tag] = hashlib.sha256(b.actions.tobytes() + b.rewards.tobytes()
                                   + b.observations.tobytes()).hexdigest()[:16]
    deterministic = hashes['v1_a'] == hashes['v1_b'] and bufs['v1_a'] == bufs['v1_b']
    same = hashes['v1_a'] == hashes['v2'] and bufs['v1_a'] == bufs['v2']
    return {'pass': deterministic and same, 'v1_deterministic': deterministic,
            'params_hash': hashes, 'buffer_hash': bufs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write-baseline', action='store_true',
                    help='chup van tay vat ly hien tai lam baseline v1 (CHI chay tren code v1)')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.write_baseline:
        with open(BASELINE, 'w', encoding='utf-8') as f:
            json.dump(physics_fingerprint(), f, indent=1)
        print('baseline ->', BASELINE)
        return 0

    res = {}
    res['T3_physics_bit_identical'] = test3_physics()
    res['T1a_env_reward_linear_in_lambda'] = test1a_env_linearity()
    res['T2b_bounds_equal_projection'] = test2b_bounds_are_projection()
    res['T1_replay_reward'], res['T2_replay_action'], agent = test1b_2_buffer()
    res['T5_projection_in_train'] = test5_projection_in_train(agent)
    res['T4_inert_v2_equals_v1'] = test4_inert_equals_v1()
    ok = all(v['pass'] for v in res.values())
    res['ALL_PASS'] = ok
    with open(os.path.join(OUT_DIR, 'acceptance.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float, ensure_ascii=False)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{'PASS' if v['pass'] else 'FAIL'}  {k}")
    print('ALL_PASS' if ok else 'CO TEST TRUOT — KHONG chay pilot')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
