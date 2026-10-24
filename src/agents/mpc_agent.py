"""MPC voi du bao hoan hao (MPC with perfect foresight)."""
import numpy as np


def identify_tes_model(env, n_grid=41):
    """NHAN DANG mo hinh noi tu chinh env (khong dat tay)."""
    from src.environment.pcm_env import PCMStorageEnv
    cfg = dict(env.config)
    cfg['safety_projection'] = False

    def sweep(mode, soc0, action):
        e = PCMStorageEnv(config=dict(cfg))
        e.reset(seed=0, options={'day': 0, 'SoC_init': soc0})
        soc, cap = [], []
        for _ in range(e.max_steps):
            s = float(1.0 - np.mean(e.pcm.phase_fraction))
            soc.append(s)
            cap.append(float(e.P_phys_max(mode)))
            e.step(np.array([action]))
            if abs(float(1.0 - np.mean(e.pcm.phase_fraction)) - s) < 1e-7:
                break
        return np.asarray(soc), np.asarray(cap)

    grid = np.linspace(env.soc_min, env.soc_max, n_grid)

    def to_grid(soc, cap):
        order = np.argsort(soc)
        return np.interp(grid, soc[order], cap[order])

    s_d, c_d = sweep('discharge', env.soc_max, 1.0)
    s_c, c_c = sweep('charge', env.soc_min, -1.0)

    e = PCMStorageEnv(config=dict(cfg))
    e.reset(seed=0, options={'day': 0, 'SoC_init': 0.5})
    s0 = 1.0 - float(np.mean(e.pcm.phase_fraction))
    n = min(180, e.max_steps)
    for _ in range(n):
        e.step(np.array([0.0]))
    s1 = 1.0 - float(np.mean(e.pcm.phase_fraction))
    leak_per_h = max(0.0, (s0 - s1) / (n * e.dt / 3600.0))

    return dict(
        soc_grid=grid,
        cap_discharge=np.clip(to_grid(s_d, c_d), 0.0, None),
        cap_charge=np.clip(to_grid(s_c, c_c), 0.0, None),
        leak_per_h=leak_per_h,
        E_lat_kWh=float(env._band_energy_J() / 3.6e6),
        soc_min=env.soc_min, soc_max=env.soc_max,
        P_charge_max=env.P_charge_max, P_discharge_max=env.P_discharge_max,
        P_chiller_max=env.P_chiller_max,
        COP_direct=env.COP_direct, COP_charge=env.COP_charge,
        chiller_ice_factor=env.chiller_ice_factor,
        plant_topology=env.plant_topology,
        soc_value_per_unit=float(getattr(env, 'soc_value_per_unit', 0.0)),
    )


class MPCController:
    """Quy hoach dong tren luoi SoC, du bao hoan hao trong chan troi."""

    def __init__(self, model, block_min=30.0, horizon_h=24.0,
                 n_soc=401, n_action=81, unmet_penalty_vnd_per_kwh=25000.0):
        self.m = model
        self.dt_h = block_min / 60.0
        self.n_blocks = int(round(horizon_h / self.dt_h))
        self.soc = np.linspace(model['soc_min'], model['soc_max'], n_soc)
        self.actions = np.linspace(-1.0, 1.0, n_action)
        self.unmet_penalty = float(unmet_penalty_vnd_per_kwh)

    def _transition(self, soc, price, load, actions=None):
        """Mot buoc cua mo hinh noi, vector hoa tren (n_soc, n_action)."""
        m = self.m
        A = (self.actions if actions is None else np.atleast_1d(actions))[None, :]
        S = soc[:, None]
        cap_d = np.interp(S, m['soc_grid'], m['cap_discharge'])
        cap_c = np.interp(S, m['soc_grid'], m['cap_charge'])

        e_dis = np.maximum(S - m['soc_min'], 0.0) * m['E_lat_kWh'] / self.dt_h
        e_chg = np.maximum(m['soc_max'] - S, 0.0) * m['E_lat_kWh'] / self.dt_h

        p_dis = np.where(A > 0, np.minimum(np.minimum(A * m['P_discharge_max'], cap_d),
                                           np.minimum(load, e_dis)), 0.0)
        p_chg = np.where(A < 0, np.minimum(np.minimum(-A * m['P_charge_max'], cap_c), e_chg), 0.0)

        if m['plant_topology'] == 'dedicated_ice':
            direct = np.minimum(np.maximum(load - p_dis, 0.0), m['P_chiller_max'])
            grid = direct / m['COP_direct'] + p_chg / m['COP_charge']
        else:
            cap_ice = m['P_chiller_max'] * m['chiller_ice_factor']
            charging = p_chg > 0
            direct = np.minimum(np.maximum(load - p_dis, 0.0),
                                np.where(charging, cap_ice, m['P_chiller_max']))
            grid = np.where(charging, (direct + p_chg) / m['COP_charge'],
                            direct / m['COP_direct'])

        unmet = np.maximum(load - p_dis - direct, 0.0)
        cost = grid * price * self.dt_h + unmet * self.dt_h * self.unmet_penalty
        d_soc = ((p_chg - p_dis) * self.dt_h / max(m['E_lat_kWh'], 1e-9)
                 - m['leak_per_h'] * self.dt_h)
        return np.clip(S + d_soc, m['soc_min'], m['soc_max']), cost

    def _backward(self, prices, loads):
        """Quy hoach dong nguoc; tra ve bang chinh sach (n_blocks, n_soc)."""
        n = min(self.n_blocks, len(prices), len(loads))
        V = -self.m['soc_value_per_unit'] * self.soc
        policy = np.zeros((n, self.soc.size), dtype=int)
        for k in range(n - 1, -1, -1):
            s_next, cost = self._transition(self.soc, float(prices[k]), float(loads[k]))
            Q = cost + np.interp(s_next, self.soc, V)
            policy[k] = np.argmin(Q, axis=1)
            V = Q[np.arange(self.soc.size), policy[k]]
        return policy

    def plan(self, prices, loads, soc_now):
        """Hanh dong toi uu cho chang dau tien (dung trong vong dieu khien lui)."""
        policy = self._backward(prices, loads)
        i = int(np.argmin(np.abs(self.soc - float(soc_now))))
        return float(self.actions[policy[0, i]])

    def plan_sequence(self, prices, loads, soc_now):
        """Chuoi hanh dong VONG HO tu MOT luot DP — dung de kiem tinh toi uu cua DP."""
        policy = self._backward(prices, loads)
        soc, acts = float(soc_now), []
        for k in range(policy.shape[0]):
            i = int(np.argmin(np.abs(self.soc - soc)))
            a = float(self.actions[policy[k, i]])
            acts.append(a)
            s_next, _ = self._transition(np.array([soc]), float(prices[k]), float(loads[k]),
                                         actions=np.array([a]))
            soc = float(s_next[0, 0])
        return np.asarray(acts)

    def simulate_schedule(self, actions, prices, loads, soc_now):
        """Chi phi noi cua mot lich cho truoc — de kiem DP khong te hon cac nghiem khoi tao."""
        soc = np.array([float(soc_now)])
        total = 0.0
        for k in range(min(len(actions), len(prices), len(loads))):
            s_next, cost = self._transition(soc, float(prices[k]), float(loads[k]),
                                            actions=np.array([float(actions[k])]))
            total += float(cost[0, 0])
            soc = s_next[:, 0]
        return total - self.m['soc_value_per_unit'] * float(soc[0])
