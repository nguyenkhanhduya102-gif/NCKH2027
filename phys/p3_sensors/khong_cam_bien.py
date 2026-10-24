"""P3 bo sung — phu luc A cua: cau hinh KHONG cam bien trong PCM, chi dong ho nang luong."""
import argparse
import json
import os
import subprocess
import time

import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.estimation.estimator import OpenLoopModel

from phys.p2_map import analyze as A2
from phys.p2_map import data as D2

from . import analyze as A
from . import config as C
from . import estimate as E
from . import replay as R
from . import run_p3 as RP

OUT = os.path.join(C.OUT_DIR, 'khong_cam_bien')
VARIANTS = ('N0', 'N1')
SEEDS = C.SEEDS_MAIN
REF = (0, 3, 5)
REPORT_ALSO = (C.DEFAULT, (0, 5, 15))
REPRO_KEY = ((0, 3, 5), 'A', None, 0)
OK_TAGS = ('pcrl-v3-frozen', 'pcrl-v3-explore')

NA_RATIO, NA_CI_LOW = 1.5, 1.0
NB_SOC_RMSE = 0.05
NC_FRAC = C.P3D_FRAC


def _git(*a):
    return subprocess.run(['git', *a], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()


def require_src_ok():
    """Src/ sach VA trung mot trong OK_TAGS (P4: tuy chon moi mac dinh tat, env mac dinh trung tung bit."""
    if _git('status', '--porcelain', '--', 'src'):
        raise SystemExit('TU CHOI: src/ co thay doi chua commit')
    hit = [t for t in OK_TAGS if _git('tag', '-l', t) and not _git('diff', t, 'HEAD', '--', 'src')]
    if not hit:
        raise SystemExit(f'TU CHOI: src/ khong trung tag nao trong {OK_TAGS}')
    return {'git_hash': _git('rev-parse', '--short', 'HEAD'), 'src_trung_tag': hit}


def require_repro():
    p = os.path.join(OUT, 'tai_lap.json')
    if not os.path.exists(p) or not json.load(open(p, encoding='utf-8'))['ok']:
        raise SystemExit('TU CHOI: chua qua buoc (0) kiem tai lap duoi HEAD')


def _env_for(pol, load):
    """Chi dung env nhu `phys.p1_sop.states.make_env_and_policy` (khong nap mo hinh SAC)."""
    if pol.startswith('ckpt_'):
        d = C.P1.CKPT_DIRS[pol]
        cfg = json.load(open(os.path.join(d, 'model.config.json'), encoding='utf-8'))['env_config_eval']
        return PCMStorageEnv(dict(cfg, load_scenario=load, domain_randomization=False))
    return PCMStorageEnv(make_train_env_config(domain_randomization=False, safety_projection=True, load_scenario=load))


def initial_states(rec, episodes, model, skip=()):
    """H0 (n_ep, n_khoi), mt0 (n_ep, n_khoi) cua mo hinh rut gon tu plant ngay sau reset. T sau reset PHAI trung rec['T0'] tung bit."""
    n = len(episodes)
    H0 = np.full((n, len(model._blocks)), np.nan)
    mt0 = np.zeros((n, len(model._blocks)), dtype=bool)
    env, cur = None, None
    for i, e in enumerate(episodes):
        if i in skip:
            continue
        if (e['policy'], e['load']) != cur:
            del env
            cur = (e['policy'], e['load'])
            env = _env_for(*cur)
        env.reset(seed=e['day'], options={'day': e['day']})
        if not np.array_equal(env.pcm.T, rec['T0'][i]):
            raise SystemExit(f'TU CHOI: reset episode {i} ({e}) khong trung T0 da ghi tung bit')
        H0[i] = [env.pcm.H[b].mean() for b in model._blocks]
        mt0[i] = [env.pcm.hysteresis.melting[b].any() for b in model._blocks]
    del env
    return H0, mt0


def run_n0(rec, seed, nom, skip_eps=()):
    return E.run_e1(rec, (), C.CLASS_MAIN, seed, None, nom, np.zeros(C.P1.N_COARSE), skip_eps)


def run_n1(rec, seed, nom, H0, mt0, skip_eps=()):
    """Nhu nhanh mo hinh ho cua `run_e1` (cung bo cam bien (0,) -> cung chuoi ngau nhien dong ho), chi khac trang thai dau ngay."""
    sens = E.SensorSuiteP3(seed, (0,), C.CLASS_MAIN)
    est = OpenLoopModel(nom)
    snap_of = {int(s): i for i, s in enumerate(rec['snap_step'])}
    soc_hat = np.full(len(rec['snap_step']), np.nan)
    thx_hat = np.full(len(rec['snap_step']), np.nan)
    ep, P, dt = rec['ep'], rec['P_kW'], float(rec['dt'])
    skip = set(int(x) for x in skip_eps)
    cur = -1
    for i in range(len(ep)):
        if int(ep[i]) in skip:
            continue
        if ep[i] != cur:
            cur = int(ep[i])
            est.reset(C.UKF_PRIOR_SOC)
            if H0 is not None:
                est.H = H0[cur].copy()
                est.model.melting = mt0[cur].copy()
        est.step(None, sens.read_power(P[i]), dt)
        j = snap_of.get(i)
        if j is not None:
            f = est.features()
            soc_hat[j], thx_hat[j] = f['SoC'], f['T_hx']
    return {'soc_hat': soc_hat, 'thx_hat': thx_hat, 'n_clip': 0, 'nut_con': []}


def _run_path(split, var, seed):
    return os.path.join(OUT, split, 'runs', f'{var}_s{seed}.npz')


def _save(path, rec, r):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, snap_state=rec['snap_state'], snap_hour=rec['snap_hour'], soc_hat=r['soc_hat'], thx_hat=r['thx_hat'],
                        p3_data_fingerprint=np.asarray(C.data_fingerprint()))
    os.replace(tmp, path)


def _load_split(split):
    rec, meta = R.load(split)
    if not meta['kiem_tai_lap']['ok']:
        raise SystemExit('TU CHOI: quy dao chua tai lap tung bit')
    eps = meta['kiem_tai_lap']['episodes']
    skip = [i for i, e in enumerate(eps) if e['policy'] == C.FORCED_POLICY]
    return rec, eps, skip


def stage_tai_lap():
    """(0) Chay lai mot lan chay P3 da luu tren dev duoi HEAD; so tung bit. Dat thi moi cho buoc (1)-(3)."""
    g = require_src_ok()
    rec, _eps, skip = _load_split('dev')
    s, cls, f, sd = REPRO_KEY
    t0 = time.time()
    r = E.run_e1(rec, s, cls, sd, f, E.nominal(), RP.load_rrep(), skip)
    old = RP.load_run('dev', s, cls, f, sd, 'E1')
    same = {k: bool(np.array_equal(np.asarray(r[k]), old[k], equal_nan=True)) for k in ('soc_hat', 'thx_hat')}
    out = {'lan_chay': C.set_key(s, cls, f, sd, 'E1'), 'trung_tung_bit': same, 'ok': all(same.values()), **g, 'giay': time.time() - t0}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, 'tai_lap.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"Tai lap {out['lan_chay']} duoi HEAD {g['git_hash']} ({g['src_trung_tag']}): {same} -> {'DAT' if out['ok'] else 'KHONG DAT'}")


def stage_run(split):
    require_src_ok()
    require_repro()
    rec, eps, skip = _load_split(split)
    nom = E.nominal()
    model = OpenLoopModel(nom).model
    t0 = time.time()
    H0, mt0 = initial_states(rec, eps, model, set(skip))
    print(f'  trang thai dau ngay: {len(eps) - len(skip)} episode trung T0 tung bit ({time.time() - t0:.0f} s)', flush=True)
    for var in VARIANTS:
        for sd in SEEDS:
            path = _run_path(split, var, sd)
            if os.path.exists(path):
                continue
            t1 = time.time()
            r = run_n0(rec, sd, nom, skip) if var == 'N0' else run_n1(rec, sd, nom, H0, mt0, skip)
            _save(path, rec, r)
            print(f'  {var}_s{sd} ({time.time() - t1:.0f} s; tong {time.time() - t0:.0f} s)', flush=True)


def _load_n(split, var, seed):
    z = np.load(_run_path(split, var, seed))
    if str(z['p3_data_fingerprint']) != C.data_fingerprint():
        raise SystemExit(f'TU CHOI: {var}_s{seed} sinh voi dau tay du lieu khac')
    return {k: z[k] for k in z.files}


def paired_ratio(rows, e_n, e_r, n_boot=C.N_BOOT):
    """Rho = RMSE(e_n)/RMSE(e_r) tren cung dong + CI95 bootstrap khoi ngay."""
    e_n, e_r = np.asarray(e_n, dtype=float), np.asarray(e_r, dtype=float)
    v = np.isfinite(e_n) & np.isfinite(e_r)
    rm = lambda x: float(np.sqrt(np.mean(x ** 2)))
    fn = lambda i: (rm(e_n[i][v[i]]) / rm(e_r[i][v[i]])) if v[i].any() and rm(e_r[i][v[i]]) > 0 else None
    return fn(np.arange(len(e_n))), A2.boot(rows, fn, n_boot=n_boot, seed=C.BOOT_SEED)


def soc_rmse(runs, state_rows, hour_min=None):
    """RMSE(SoC_hat - SoC that) tren cac trang thai `state_rows` (mot dong moi trang thai), gop hat giong."""
    soc = {r['state_id']: r['soc'] for r in state_rows}
    err = []
    for run in runs:
        for j, s in enumerate(run['snap_state']):
            s = int(s)
            if s in soc and (hour_min is None or run['snap_hour'][j] >= hour_min) and np.isfinite(run['soc_hat'][j]):
                err.append(run['soc_hat'][j] - soc[s])
    return float(np.sqrt(np.mean(np.square(err)))) if err else float('nan'), len(err)


def config_block(runs, truth_rows, state_all, state_bind, maps):
    """Chi so cua mot cau hinh (gop 5 hat giong): sai so do do xa/nap nhu P3 + RMSE SoC."""
    rr = [A.run_rows(r, 'E1', truth_rows, r['snap_state']) for r in runs]
    out = {'xa': A.pooled(rr, 'E1', maps, 'dis', with_ci=True), 'nap_mo_ta': A.pooled(rr, 'E1', maps, 'chg'),
           'xa_sau_2h': A.pooled(rr, 'E1', maps, 'dis', converged_only=True)}
    for name, rows, h in (('soc_moi_anh', state_all, None), ('soc_vung_chan', state_bind, None), ('soc_sau_2h', state_all, C.CONVERGED_H)):
        out[name] = dict(zip(('rmse', 'n'), soc_rmse(runs, rows, h)))
    return out, rr


def _em(rr, maps):
    rows = [r for x in rr for r in x]
    sc = A.score(rows, 'E1', maps, 'dis')
    return sc['rows'], sc['e_m']


def verdicts(res):
    n0, n1 = res['cau_hinh']['N0'], res['cau_hinh']['N1']
    rho, lo = res['ty_so_ghep_cap']['N0']['rho'], res['ty_so_ghep_cap']['N0']['ci95'][0]
    na = rho >= NA_RATIO and lo > NA_CI_LOW
    s0, s1 = n0['soc_moi_anh']['rmse'], n1['soc_moi_anh']['rmse']
    nb = 'du_khong_can_moc' if s0 <= NB_SOC_RMSE else ('du_khi_co_moc' if s1 <= NB_SOC_RMSE else 'khong_du')
    nc = n0['xa']['lan_can_vuot_eps'] <= NC_FRAC
    return {'N-A': 'dat' if na else 'khong_dat', 'N-B': nb, 'N-C': 'dat' if nc else 'khong_dat',
            'N-C_N1_bao_kem': n1['xa']['lan_can_vuot_eps'],
            'rho_N1_mo_ta': res['ty_so_ghep_cap']['N1']['rho'], 'rho_N1_ci95': res['ty_so_ghep_cap']['N1']['ci95']}


def stage_analyze(split):
    path = os.path.join(OUT, f'p3b_{split}.json')
    if split == 'test':
        g = require_src_ok()
        require_repro()
        if os.path.exists(path):
            raise SystemExit('TU CHOI: p3b_test.json da ton tai — tap kiem chi doc MOT lan')
    else:
        g = {'git_hash': _git('rev-parse', '--short', 'HEAD')}
    truth_dev, _ = A.truth('dev')
    maps = A.fit_maps(truth_dev)
    truth_t, _ = A.truth(split)
    all_rows, _ = D2.table(split, C.H_F_MAIN)
    state_all = [r for r in all_rows if r['direction'] == 'dis' and r['policy'] != C.FORCED_POLICY]
    bind_ids = {r['state_id'] for r in truth_t}
    state_bind = [r for r in state_all if r['state_id'] in bind_ids]
    seeds_ref = [sd for sd in SEEDS if os.path.exists(os.path.join(RP._runs_dir(split), C.set_key(REF, 'A', None, sd, 'E1') + '.npz'))]
    if split == 'test' and seeds_ref != list(SEEDS):
        raise SystemExit(f'TU CHOI: tap kiem thieu lan chay tham chieu {REF} (co {seeds_ref})')
    res = {'split': split, 'fingerprint': C.fingerprint(), 'p3_data_fingerprint': C.data_fingerprint(), **g,
           'tieu_chi': {'NA_RATIO': NA_RATIO, 'NA_CI_LOW': NA_CI_LOW, 'NB_SOC_RMSE': NB_SOC_RMSE, 'NC_FRAC': NC_FRAC},
           'hat_giong_tham_chieu': seeds_ref, 'cau_hinh': {}, 'ty_so_ghep_cap': {}, 'bao_kem': {}}
    ref_runs = [RP.load_run(split, REF, 'A', None, sd, 'E1') for sd in seeds_ref]
    res['cau_hinh']['ref_0-3-5'], rr_ref = config_block(ref_runs, truth_t, state_all, state_bind, maps)
    if split == 'test':
        old = json.load(open(os.path.join(C.OUT_DIR, 'p3_test.json'), encoding='utf-8'))['theo_uoc_luong']['E1']['xa']
        o = old[C.set_key(REF, 'A')]['rmse_do_kW']
        if abs(o - res['cau_hinh']['ref_0-3-5']['xa']['rmse_do_kW']) > 1e-9:
            raise SystemExit(f"TU CHOI: tinh lai {REF} lech p3_test.json ({res['cau_hinh']['ref_0-3-5']['xa']['rmse_do_kW']} != {o})")
    rows_r, em_r = _em(rr_ref, maps)
    for var in VARIANTS:
        runs = [_load_n(split, var, sd) for sd in SEEDS]
        res['cau_hinh'][var], rr = config_block(runs, truth_t, state_all, state_bind, maps)
        rows_n, em_n = _em([rr[SEEDS.index(sd)] for sd in seeds_ref], maps)
        if [r['state_id'] for r in rows_n] != [r['state_id'] for r in rows_r]:
            raise SystemExit(f'TU CHOI: dong {var} khong ghep cap duoc voi tham chieu')
        rho, ci95 = paired_ratio(rows_n, em_n, em_r)
        res['ty_so_ghep_cap'][var] = {'rho': rho, 'ci95': ci95}
    for s in REPORT_ALSO:
        try:
            runs = [RP.load_run(split, s, 'A', None, sd, 'E1') for sd in SEEDS]
        except FileNotFoundError:
            continue
        res['bao_kem']['n' + '-'.join(map(str, s))], _ = config_block(runs, truth_t, state_all, state_bind, maps)
    res['ket_luan'] = verdicts(res) if split == 'test' else None
    os.makedirs(OUT, exist_ok=True)
    RP._json(path, res)
    for k in ('ref_0-3-5',) + VARIANTS:
        c = res['cau_hinh'][k]
        print(f"  {k:10s} RMSE do (xa, chan) {c['xa']['rmse_do_kW']:.2f} kW | qua cao {c['xa']['qua_cao_do']:.3f} | "
              f"lan can vuot {c['xa']['lan_can_vuot_eps']:.3f} | RMSE SoC {c['soc_moi_anh']['rmse']:.3f}")
    for v in VARIANTS:
        print(f"  rho {v} = {res['ty_so_ghep_cap'][v]['rho']:.2f} {res['ty_so_ghep_cap'][v]['ci95']}")
    if res['ket_luan']:
        print(f"  KET LUAN: {res['ket_luan']}")
    print(f'  -> {os.path.relpath(path, C.ROOT)}')


def stage_test():
    fail = []

    def check(name, ok, info=''):
        print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
        if not ok:
            fail.append(name)

    rec_all, eps, _ = _load_split('dev')
    n_step = int(np.sum(rec_all['ep'] == 0))
    snaps = rec_all['snap_step'] < n_step
    rec = {'T': rec_all['T'][:n_step], 'P_kW': rec_all['P_kW'][:n_step], 'ep': rec_all['ep'][:n_step], 'T0': rec_all['T0'][:1],
           'snap_step': rec_all['snap_step'][snaps], 'snap_state': rec_all['snap_state'][snaps],
           'snap_hour': rec_all['snap_hour'][snaps], 'dt': rec_all['dt']}
    del rec_all
    nom = E.nominal()
    t0 = time.time()
    a = run_n0(rec, 0, nom)
    t_ep = time.time() - t0
    b = E.run_e1(rec, (0,), 'A', 0, 'mat', nom, np.zeros(30))
    check('K1 N0 = nhanh "mat" cua bo {0} tung bit', all(np.array_equal(a[k], b[k], equal_nan=True) for k in ('soc_hat', 'thx_hat')),
          f'({n_step} buoc, {t_ep:.1f} s)')
    c = run_n1(rec, 0, nom, None, None)
    check('K2 N1 voi tien nghiem 0,5 = N0 tung bit', all(np.array_equal(a[k], c[k], equal_nan=True) for k in ('soc_hat', 'thx_hat')))
    model = OpenLoopModel(nom).model
    H0, mt0 = initial_states(rec, eps[:1], model)
    check('K3 reset tai lap T0 tung bit (episode 0)', bool(np.all(np.isfinite(H0))))
    env = _env_for(eps[0]['policy'], eps[0]['load'])
    env.reset(seed=eps[0]['day'], options={'day': eps[0]['day']})
    soc0 = float(1.0 - np.mean(env.pcm.phase_fraction))
    check('K4 plant reset deu 30 nut (gia dinh cong 1)', bool(np.ptp(env.pcm.H) == 0.0), f'SoC0 = {soc0:.3f}')
    del env
    d = run_n1(rec, 0, nom, H0, mt0)
    est = OpenLoopModel(nom)
    est.reset(0.5)
    est.H, est.model.melting = H0[0].copy(), mt0[0].copy()
    check('K5 N1 khoi dau dung SoC that', abs(est.features()['SoC'] - soc0) < 1e-6, f"{est.features()['SoC']:.4f} vs {soc0:.4f}")
    check('K6 N1 khong NaN', bool(np.all(np.isfinite(d['soc_hat'])) and np.all(np.isfinite(d['thx_hat']))))
    check('K7 N1 khac N0 khi SoC0 xa 0,5', abs(soc0 - 0.5) < 0.05 or not np.array_equal(a['soc_hat'], d['soc_hat']))

    rows = [{'load': 'x', 'day': i % 10, 'state_id': i} for i in range(200)]
    rng = np.random.default_rng(1)
    er = rng.normal(0, 3, 200)
    r1, ci1 = paired_ratio(rows, er, er)
    check('K8 rho(e, e) = 1, CI [1, 1]', abs(r1 - 1) < 1e-12 and abs(ci1[0] - 1) < 1e-12 and abs(ci1[1] - 1) < 1e-12)
    r2, ci2 = paired_ratio(rows, 2 * er, er)
    check('K8 rho(2e, e) = 2', abs(r2 - 2) < 1e-12 and abs(ci2[0] - 2) < 1e-12)
    runs = [{'snap_state': np.arange(5), 'snap_hour': np.arange(5.0), 'soc_hat': np.array([0.5, 0.6, 0.7, 0.8, np.nan])}]
    srows = [{'state_id': i, 'soc': 0.5 + 0.1 * i} for i in range(5)]
    check('K9 RMSE SoC = 0 khi dung, bo NaN', soc_rmse(runs, srows) == (0.0, 4))
    check('K9 RMSE SoC loc sau 2 h', soc_rmse(runs, srows, 2.0)[1] == 2)

    def fake(rho0, lo0, s0, s1, lc0):
        blk = lambda s, lc: {'soc_moi_anh': {'rmse': s}, 'xa': {'lan_can_vuot_eps': lc}}
        return {'cau_hinh': {'N0': blk(s0, lc0), 'N1': blk(s1, 0.0)},
                'ty_so_ghep_cap': {'N0': {'rho': rho0, 'ci95': [lo0, rho0 + 1]}, 'N1': {'rho': 1.1, 'ci95': [0.9, 1.3]}}}
    v = verdicts(fake(2.0, 1.4, 0.2, 0.03, 0.01))
    check('K10 du doan khai truoc -> N-A dat, N-B du khi co moc, N-C dat',
          v['N-A'] == 'dat' and v['N-B'] == 'du_khi_co_moc' and v['N-C'] == 'dat', str(v))
    check('K10 rho 1,6 nhung CI duoi 0,95 -> N-A khong dat', verdicts(fake(1.6, 0.95, 0.2, 0.03, 0.01))['N-A'] == 'khong_dat')
    check('K10 rho 1,4 -> N-A khong dat', verdicts(fake(1.4, 1.2, 0.2, 0.03, 0.01))['N-A'] == 'khong_dat')
    check('K10 SoC N0 0,04 -> du khong can moc', verdicts(fake(2.0, 1.4, 0.04, 0.03, 0.01))['N-B'] == 'du_khong_can_moc')
    check('K10 SoC ca hai > 0,05 -> khong du', verdicts(fake(2.0, 1.4, 0.2, 0.08, 0.01))['N-B'] == 'khong_du')
    check('K10 lan can vuot 6 % -> N-C khong dat', verdicts(fake(2.0, 1.4, 0.2, 0.03, 0.06))['N-C'] == 'khong_dat')
    print(f"\n{'TAT CA DAT' if not fail else 'LOI: ' + ', '.join(fail)}  (uoc tinh 1 lan chay tap kiem ~ {t_ep * 168:.0f} s)")
    raise SystemExit(1 if fail else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('test', 'tai_lap', 'run', 'analyze'))
    ap.add_argument('--split', choices=('dev', 'test'), default='dev')
    a = ap.parse_args()
    {'test': stage_test, 'tai_lap': stage_tai_lap, 'run': lambda: stage_run(a.split), 'analyze': lambda: stage_analyze(a.split)}[a.stage]()


if __name__ == '__main__':
    main()
