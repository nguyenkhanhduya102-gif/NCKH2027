"""Bo cam bien, R_rep 30 nut, va hai bo uoc luong dac trung cho P3 (de xuat muc 2-3)."""
import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.estimation.estimator import OpenLoopModel, PhaseStateEstimator, interp_weights, nominal_from_env
from src.estimation.reduced_be import ReducedModelBE
from src.estimation.sensors import SensorSuite
from src.evaluate import make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy

from phys.p1_sop import config as P1

from . import config as C


class SensorSuiteP3(SensorSuite):
    def __init__(self, seed, nodes, cls, bias_node=None, bias_K=0.0):
        super().__init__(seed, {'pcm_nodes': tuple(int(x) for x in nodes), 'pcm_class': 'A' if cls == 'AA' else cls})
        self.cls = cls
        self.bias_mask = (self.nodes == bias_node) if bias_node is not None else np.zeros(self.nodes.size, dtype=bool)
        self.bias_K = float(bias_K)

    def _tol(self, T):
        a, b = C.PT100_TOL[self.cls]
        return a + b * np.abs(T)

    def read_pcm(self, T_true_nodes):
        T = np.asarray(T_true_nodes, dtype=float)
        y = T + self.u_T * self._tol(T) + self.rng.normal(0.0, self.cfg['sigma_T'] * self.cfg['sigma_scale'], T.size)
        y = y + self.bias_K * self.bias_mask
        return self._quant(y)

    def nominal_R_diag(self, T_ref):
        tol = self._tol(np.full(self.nodes.size, T_ref))
        r = self.cfg['resolution']
        return (tol / np.sqrt(3.0)) ** 2 + self.cfg['sigma_T'] ** 2 + r * r / 12.0


def fault_node(nodes):
    hx = [x for x in nodes if x in C.HX_NODES]
    return min(hx) if hx else min(nodes)


def effective(nodes, fault):
    """(nut con lai, nut bi lech, do lech K) cho mot loi."""
    nodes = tuple(sorted(nodes))
    if not fault:
        return nodes, None, 0.0
    fn = fault_node(nodes)
    if fault == 'mat':
        return tuple(x for x in nodes if x != fn), None, 0.0
    return nodes, fn, (-C.FAULT_K if fault == 'bias_am' else C.FAULT_K)


def nominal():
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False))
    nom = nominal_from_env(env)
    del env
    return nom


def rrep_all_nodes(n_days=C.RREP_DAYS):
    """R_rep (degC^2) moi nut 0..29 = lon hon trong hai chinh sach cua MSE(T noi suy tu enthalpy khoi that - T nut that)."""
    nodes = np.arange(P1.N_COARSE)
    res = {}
    for pname in ('rulebased', 'excitation'):
        env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=C.RREP_LOAD))
        m = ReducedModelBE.from_config(nominal_from_env(env))
        W = interp_weights(nodes, m)
        pol = make_rulebased_policy() if pname == 'rulebased' else excitation_policy(np.random.default_rng(C.RREP_EXC_SEED))
        E = []
        for day in range(n_days):
            if day == 0:
                obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': C.RREP_SOC0})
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
                obs, _, term, trunc, info = env.step(np.array([a]))
                done = term or trunc
                Hc = np.array([env.pcm.H[b].mean() for b in m._blocks])
                mtc = np.array([env.pcm.hysteresis.melting[b].any() for b in m._blocks])
                E.append(W @ m.H_to_T(Hc, mtc) - env.pcm.T[nodes])
        res[pname] = np.mean(np.array(E) ** 2, axis=0)
        del env
    return np.maximum(res['rulebased'], res['excitation']), {k: v.tolist() for k, v in res.items()}


def run_e1(rec, nodes, cls, seed, fault, nom, rrep, skip_eps=()):
    """Tra ve (soc_hat, thx_hat) tai moi anh chup cua rec (thu tu snap_step). `skip_eps`: episode bo qua (cuong_buc — phan tich da."""
    eff, bnode, bK = effective(nodes, fault)
    sens = SensorSuiteP3(seed, eff if eff else (0,), cls, bnode, bK)
    if eff:
        est = PhaseStateEstimator(nom, sensor_nodes=eff, R_diag=sens.nominal_R_diag(0.0) + np.asarray(rrep)[list(eff)],
                                  cfg={'meas_model': 'interp'})
    else:
        est = OpenLoopModel(nom)
    snap_of = {int(s): i for i, s in enumerate(rec['snap_step'])}
    soc_hat = np.full(len(rec['snap_step']), np.nan)
    thx_hat = np.full(len(rec['snap_step']), np.nan)
    ep, T, P, dt = rec['ep'], rec['T'], rec['P_kW'], float(rec['dt'])
    cur = -1
    idx = list(eff)
    skip = set(int(x) for x in skip_eps)
    for i in range(len(ep)):
        if int(ep[i]) in skip:
            continue
        if ep[i] != cur:
            cur = int(ep[i])
            est.reset(C.UKF_PRIOR_SOC)
            if eff:
                est.observe(sens.read_pcm(rec['T0'][cur][idx]))
        y = sens.read_pcm(T[i][idx]) if eff else None
        est.step(y, sens.read_power(P[i]), dt)
        j = snap_of.get(i)
        if j is not None:
            f = est.features()
            soc_hat[j], thx_hat[j] = f['SoC'], f['T_hx']
    return {'soc_hat': soc_hat, 'thx_hat': thx_hat, 'n_clip': int(getattr(est, 'n_clip', 0)), 'nut_con': list(eff)}


def interp_profile(nodes, y):
    return np.interp(np.arange(P1.N_COARSE), np.asarray(nodes, dtype=float), np.asarray(y, dtype=float))


def run_e2(rec, nodes, cls, seed, fault):
    eff, bnode, bK = effective(nodes, fault)
    n = len(rec['snap_step'])
    if not eff:
        return {'thx_hat': np.full(n, np.nan), 'twall_hat': np.full(n, np.nan), 'nut_con': []}
    sens = SensorSuiteP3(seed, eff, cls, bnode, bK)
    thx, tw = np.empty(n), np.empty(n)
    idx = list(eff)
    for j, s in enumerate(rec['snap_step']):
        prof = interp_profile(eff, sens.read_pcm(rec['T'][s][idx]))
        thx[j], tw[j] = float(np.mean(prof[:P1.N_HX])), float(prof[0])
    return {'thx_hat': thx, 'twall_hat': tw, 'nut_con': list(eff)}
