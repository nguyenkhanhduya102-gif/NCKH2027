"""Xem README."""
import argparse
import numpy as np
from scipy import stats as sps

from src.environment.pcm_env import PCMStorageEnv
from src.agents.env_config import make_train_env_config
from src.surrogates.reduced import ReducedTwin
from src.surrogates.residual import mushiness
from src.experiments.exp1_residual import excitation_policy

VARIANTS = [('M00', 1, False), ('M10', 5, False), ('M01', 1, True), ('M11', 5, True)]


def classify(f, melting_share):
    mf = float(np.mean(f))
    if mf <= 0.02:
        return 'solid'
    if mf >= 0.98:
        return 'liquid'
    return 'front_melt' if melting_share >= 0.5 else 'front_freeze'


def make_env(**over):
    cfg = make_train_env_config(physics_weight=1.0, safety_projection=False,
                                domain_randomization=False)
    cfg.update({'residual_source': 'reduced', 'frame_stack': 1})
    cfg.update(over)
    return PCMStorageEnv(config=cfg)


def rollout(env, policy, soc_init, day, ep_id, n_steps=None):
    """Mot quy dao twin; moi buoc danh gia CA BON bien the tren cung dau vao."""
    models = {tag: ReducedTwin(env.pcm, constant_k=ck, coarsen=co)
              for tag, co, ck in VARIANTS}
    obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': soc_init})
    rows = []
    n_steps = n_steps or env.max_steps
    for _ in range(n_steps):
        H_before = env.pcm.H.copy()
        f_before = env.pcm.phase_fraction.copy()
        melting = env.pcm.hysteresis.get_hysteresis_state()
        a = policy(env, obs, info)
        obs, _r, term, trunc, info = env.step(np.array([a]))
        H_after = env.pcm.H.copy()
        Q = env.last_Q_source
        dx, E_char = env.pcm.dx, env.E_char
        domain = dx * H_before.size

        rec = {'regime': classify(f_before, float(np.mean(melting)) if melting.size else 0.0),
               'm_bar': float(np.mean(mushiness(f_before))),
               'g_mushy': float(np.mean((f_before > 1e-3) & (f_before < 1 - 1e-3))),
               'std_f': float(np.std(f_before)),
               'dH_rms': float(np.sqrt(np.mean(np.diff(H_before) ** 2)))}
        for tag, _co, _ck in VARIANTS:
            H_pred = models[tag].predict(H_before, Q, env.dt)
            r_nodes = H_after - np.asarray(H_pred, float)
            rec[tag] = abs(float(np.sqrt(np.mean(r_nodes ** 2)) * domain / max(E_char, 1e-9)))
            f_pred = models[tag].phase_fraction(H_pred)
            rec[tag + '_dSoC'] = abs(float(np.mean(env.pcm.phase_fraction) - np.mean(f_pred)))
        rec['ep'] = ep_id
        rows.append(rec)
        if term or trunc:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, nargs='+', default=[15, 135, 196, 288])
    args = ap.parse_args()

    e0 = make_env()
    a_ = ReducedTwin(e0.pcm, freeze_hysteresis=True, coarsen=5, constant_k=True)
    b_ = ReducedTwin(e0.pcm, freeze_hysteresis=False, coarsen=5, constant_k=True)
    H, Q = e0.pcm.H.copy(), np.zeros(e0.pcm.n_nodes)
    same = np.allclose(a_.predict(H, Q, 120.0), b_.predict(H, Q, 120.0))
    print(f"co `freeze_hysteresis` co anh huong predict() khong? {'KHONG (chu chet)' if same else 'CO'}")

    rows = []
    for d in args.days:
        env = make_env()
        rows += rollout(env, excitation_policy(np.random.default_rng(d)), 'random', d, f'rand{d}')
    for soc0, amp in ((0.02, -1.0), (0.98, 1.0)):
        env = make_env()
        rows += rollout(env, lambda *_: amp, soc0, 135, f'cyc{soc0}')

    print(f"\nn = {len(rows)} buoc | phan bo che do: "
          + ", ".join(f"{k}={v}" for k, v in
                      sorted({r['regime']: sum(1 for x in rows if x['regime'] == r['regime'])
                              for r in rows}.items())))

    print(f"\n{'bien the':6s} {'median':>9} {'p90':>9} {'RMS':>9}   (|r_hat| toan bo)")
    stat = {}
    for tag, co, ck in VARIANTS:
        v = np.array([r[tag] for r in rows])
        stat[tag] = v
        print(f"{tag:6s} {np.median(v):9.4f} {np.percentile(v,90):9.4f} "
              f"{np.sqrt(np.mean(v**2)):9.4f}   coarsen={co}, constant_k={ck}")

    m00, m10, m01, m11 = (np.median(stat[t]) for t in ('M00', 'M10', 'M01', 'M11'))
    print(f"\nPHAN RA (theo median |r_hat|):")
    print(f"  phan du NEN (M00, so do + quan he H-T)       : {m00:.4f}  ({100*m00/m11:5.1f} % cua M11)")
    print(f"  tac dong LUOI THO   (M10 - M00)              : {m10-m00:+.4f}  ({100*(m10-m00)/m11:+5.1f} %)")
    print(f"  tac dong constant_k (M01 - M00)              : {m01-m00:+.4f}  ({100*(m01-m00)/m11:+5.1f} %)")
    print(f"  tuong tac (M11 - M10 - M01 + M00)            : {m11-m10-m01+m00:+.4f}")
    print(f"  TONG M11                                     : {m11:.4f}")

    print(f"\n|r_hat| median theo CHE DO PHA:")
    regs = sorted({r['regime'] for r in rows})
    print(f"  {'bien the':6s} " + " ".join(f"{g:>13}" for g in regs))
    for tag, _c, _k in VARIANTS:
        cells = []
        for g in regs:
            v = np.array([r[tag] for r in rows if r['regime'] == g])
            cells.append(f"{np.median(v):13.4f}" if v.size else f"{'-':>13}")
        print(f"  {tag:6s} " + " ".join(cells))

    print(f"\nTUONG QUAN Spearman:")
    print(f"  {'bien the':6s} {'m_bar':>8} {'g_mushy':>8} {'std_f':>8} {'dH_rms':>8} {'|dSoC| cung buoc':>17}")
    for tag, _c, _k in VARIANTS:
        v = stat[tag]
        row = [sps.spearmanr(np.array([r[k] for r in rows]), v)[0]
               for k in ('m_bar', 'g_mushy', 'std_f', 'dH_rms')]
        ds = sps.spearmanr(np.array([r[tag + '_dSoC'] for r in rows]), v)[0]
        print(f"  {tag:6s} {row[0]:+8.3f} {row[1]:+8.3f} {row[2]:+8.3f} {row[3]:+8.3f} {ds:+17.3f}")
    print("  (cot cuoi la CUNG BUOC -> chi chung minh DONG BIEN, chua phai 'du bao'; xem phan tre)")

    G = 0.5 * ((stat['M10'] - stat['M00']) + (stat['M11'] - stat['M01']))
    K = 0.5 * ((stat['M01'] - stat['M00']) + (stat['M11'] - stat['M10']))
    base = stat['M00']
    ep = np.array([r['ep'] for r in rows])

    def block_boot(fn, n_boot=2000, block=60, seed=0):
        """Moving block bootstrap: khoi 60 buoc (2 h) de giu tu tuong quan chuoi thoi gian."""
        rng = np.random.default_rng(seed)
        n = len(rows)
        starts_ok = np.array([i for i in range(n - block) if ep[i] == ep[i + block - 1]])
        n_blocks = max(1, n // block)
        out = []
        for _ in range(n_boot):
            s = rng.choice(starts_ok, size=n_blocks, replace=True)
            idx = (s[:, None] + np.arange(block)[None, :]).ravel()
            out.append(fn(idx))
        return np.percentile(out, [2.5, 97.5])

    print(f"\nPHAN RA GHEP CAP theo tung buoc (median, CI95 block bootstrap 60 buoc):")
    for name, arr in (('phan du NEN  (M00)', base), ('hieu ung LUOI (G_t)', G),
                      ('hieu ung k   (K_t)', K), ('TONG         (M11)', stat['M11'])):
        lo, hi = block_boot(lambda i, a=arr: float(np.median(a[i])))
        print(f"  {name:22s} {np.median(arr):8.4f}   CI95 [{lo:.4f}, {hi:.4f}]")
    share = lambda i: float(np.median(G[i]) / max(np.median(stat['M11'][i]), 1e-12))
    lo, hi = block_boot(share)
    print(f"  ty phan LUOI tren TONG {np.median(G)/np.median(stat['M11']):8.3f}   "
          f"CI95 [{lo:.3f}, {hi:.3f}]  <- chi cho BUOC DIEN HINH (median), khong phai toan bo residual")

    print(f"\nTUONG QUAN TRE Spearman(r_hat_t, |dSoC_(t+h)|) — cung episode:")
    print(f"  {'h (buoc)':>9} {'h (phut)':>9} {'M11':>9}")
    r11, d11 = stat['M11'], np.array([r['M11_dSoC'] for r in rows])
    for h in (0, 1, 5, 15, 30):
        ok = np.array([i for i in range(len(rows) - h) if ep[i] == ep[i + h]])
        rho = sps.spearmanr(r11[ok], d11[ok + h])[0]
        print(f"  {h:9d} {h*2:9d} {rho:+9.3f}")
    print("  h = 0 la dong bien cung buoc; h > 0 moi tra loi duoc chu 'du bao'.")


if __name__ == '__main__':
    main()
