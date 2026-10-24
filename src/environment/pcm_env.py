import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque

from ..digital_twin.pcm_model import PCMModel
from ..surrogates import make_residual_source
from .price_load import generate_price_load_data
from .reward import ZoneThermalModel, RewardModel
from .tariff import grid_emission_profile

OBS_SENSOR_EXTRA = {None: 0, 'O0': 0, 'O1a': 5, 'O1b': 7, 'O1c': 9}
EPS_P_FRAC = 0.01
P5_UA_DIR_W_M2K = {1000.0: {'dis': 180.2, 'chg': 260.1}, 500.0: {'dis': 158.2, 'chg': 217.8}}
P5_GUARD_HF = 1000.0
P5_TANG_HOURS = 3.0
P5_TANG_CHG = ((0.0, 1.0), (0.8, 0.6))

OBS_DIM = 12
ACTION_DEADBAND = 0.01
OBS_ORACLE_EXTRA = {None: 0, 'bounds': 2, 'O1a': 5, 'O1b': 7, 'O1c': 9}

COP_CHARGE_RATIO = 0.733
CHILLER_ICE_FACTOR = 0.70


class PCMStorageEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self, config=None):
        super().__init__()
        config = config or {}
        self.config = dict(config)

        self.dt = config.get('dt', 120.0)
        self.episode_hours = config.get('episode_hours', 24)
        self.steps_per_hour = int(3600 / self.dt)
        self.max_steps = self.episode_hours * self.steps_per_hour

        self.P_max = config.get('P_max', 10.0)
        self.P_charge_max = config.get('P_charge_max', self.P_max)
        self.P_discharge_max = config.get('P_discharge_max', self.P_max)
        self.COP_direct = config.get('COP_direct', config.get('COP', 3.0))
        self.COP_charge = config.get('COP_charge', COP_CHARGE_RATIO * self.COP_direct)
        self.COP = self.COP_direct
        self.P_chiller_max = config.get('P_chiller_max', 8.0)
        self.chiller_ice_factor = config.get('chiller_ice_capacity_factor', CHILLER_ICE_FACTOR)
        self.plant_topology = config.get('plant_topology', 'dedicated_ice')
        self.service_supervisor = bool(config.get('service_supervisor', False))
        if self.plant_topology not in ('dedicated_ice', 'dual_mode'):
            raise ValueError(f"plant_topology khong biet: {self.plant_topology}")
        self.h_eff = config.get('h_eff', 30000.0)

        self.material = config.get('material', 'water')
        self.cell_thickness = config.get('cell_thickness',
                                         config.get('pcm_length', 0.025))
        self.module_volume = config.get('module_volume', 0.27)
        self.n_modules = int(config.get('n_modules', 1))
        self.pcm_volume = config.get('pcm_volume', self.module_volume * self.n_modules)
        self.pcm_length = self.cell_thickness
        self.pcm_nodes = config.get('pcm_nodes', 30)
        self.volume = self.pcm_volume
        self.A_total = self.pcm_volume / self.cell_thickness
        self.tank_packing = config.get('tank_packing', 0.85)
        ref_dims = (1.00, 0.60, 0.45)
        v_vessel = self.pcm_volume / max(self.tank_packing, 1e-6)
        k = (v_vessel / (ref_dims[0] * ref_dims[1] * ref_dims[2])) ** (1.0 / 3.0)
        self.tank_dims = tuple(config.get('tank_dims', tuple(d * k for d in ref_dims)))
        self.tank_area_outer = 2.0 * (self.tank_dims[0] * self.tank_dims[1]
                                      + self.tank_dims[1] * self.tank_dims[2]
                                      + self.tank_dims[0] * self.tank_dims[2])
        self.insulation_thickness = config.get('insulation_thickness', 0.075)
        self.insulation_k = config.get('insulation_k', 0.025)
        self.film_R = config.get('film_R', 0.17)
        self.U_tank = config.get(
            'U_tank', 1.0 / (self.insulation_thickness / self.insulation_k + self.film_R))

        self.hx_fraction = config.get('hx_fraction', 0.2)
        self.n_hx = max(1, int(round(self.hx_fraction * self.pcm_nodes)))
        self.hx_area_scale = config.get('hx_area_scale', 1.0)

        mat = _material_setpoints(self.material)
        self.T_chiller = config.get('T_chiller', mat['T_chiller'])
        self.T_return = config.get('T_return', mat['T_return'])
        self.T_init_default = config.get('T_init', mat['T_init'])

        self.pcm = self._build_twin(config)

        self.physics_weight = config.get('physics_weight', 0.0)
        self.record_penalty_raw = bool(config.get('record_penalty_raw', False))
        self.residual_source = config.get('residual_source', 'reduced')
        dx_cell = self.pcm_length / self.pcm_nodes
        self.E_char = self.pcm.rho_l * self.pcm.L * dx_cell * self.n_hx
        self.residual = self._build_residual(config)

        self.safety_projection = config.get('safety_projection', False)
        self.soc_min = config.get('soc_min', 0.05)
        self.soc_max = config.get('soc_max', 0.95)
        self.soc_init = config.get('soc_init', 'random')
        self.T_min_safe = config.get('T_min_safe', self.T_chiller + 1.0)
        self.uncertainty_gate = config.get('uncertainty_gate', False)
        self.uncertainty_shrink = config.get('uncertainty_shrink', 0.5)

        self.reward_model = RewardModel(
            w_e=config.get('w_e', 1.0),
            w_c=config.get('w_c', 8.0),
            w_sw=config.get('w_sw', 0.05),
            w_ls=config.get('w_ls', 0.0),
            w_int=config.get('w_int', 0.0),
            w_unmet=config.get('w_unmet', 0.0),
            dT_max=config.get('dT_max', 3.0),
        )
        self.zone = ZoneThermalModel(
            floor_area=config.get('floor_area', 11345.0),
            T_set=config.get('T_set', 24.0),
            comfort_band=config.get('comfort_band', 1.0),
            mass_per_area=config.get('mass_per_area', 120e3),
            ua_per_area=config.get('ua_per_area', 0.96),
        )

        self.price_scenario = config.get('price_scenario', 'tou_evn')
        self.load_scenario = config.get('load_scenario', 'hanoi')
        self.n_days = config.get('n_days', 365)
        self.prices, self.loads, self.weekdays = generate_price_load_data(
            n_days=self.n_days, seed=config.get('data_seed', 42),
            price_scenario=self.price_scenario, load_scenario=self.load_scenario,
            samples_per_hour=self.steps_per_hour)
        self.emissions = np.array([grid_emission_profile(
            24 * self.steps_per_hour, weekday=int(self.weekdays[d]),
            samples_per_hour=self.steps_per_hour)
                                   for d in range(self.n_days)])
        self.hourly_prices = self.prices.reshape(
            self.n_days, 24, self.steps_per_hour).mean(axis=2)

        self.domain_randomization = config.get('domain_randomization', False)
        self._h_eff_nom = self.h_eff
        self._COP_nom = self.COP_direct
        self._COP_charge_nom = self.COP_charge
        self._U_amb_nom = self.pcm.U_amb
        self.dr_ranges = config.get('dr_ranges', {
            'h_eff': 0.30, 'COP': 0.15, 'U_amb': 0.50, 'obs_noise': 0.02,
            'T_init': (self.T_init_default - 3.0, self.T_init_default + 5.0),
        })

        self.obs_oracle = config.get('obs_oracle', None)
        if self.obs_oracle not in OBS_ORACLE_EXTRA:
            raise ValueError(f"obs_oracle khong biet: {self.obs_oracle}")
        self.o1_nodes = tuple(config.get('o1_nodes', (0, 3, 5)))
        self.obs_sensor = config.get('obs_sensor', None)
        if self.obs_sensor not in OBS_SENSOR_EXTRA:
            raise ValueError(f"obs_sensor khong biet: {self.obs_sensor}")
        if self.obs_sensor and self.obs_oracle:
            raise ValueError('obs_sensor va obs_oracle khong dung chung')
        self.guard_source = config.get('guard_source', None)
        if self.guard_source not in (None, 'true'):
            raise ValueError(f"guard_source khong biet: {self.guard_source}")
        self.diag_unmet = bool(config.get('diag_unmet', False))
        self.diag_unmet_path = config.get('diag_unmet_path', None)
        if self.diag_unmet and not self.diag_unmet_path:
            raise ValueError('diag_unmet can diag_unmet_path')
        self.plant_ua = config.get('plant_ua', None)
        if self.plant_ua not in (None, 'p1_dir'):
            raise ValueError(f"plant_ua khong biet: {self.plant_ua}")
        self.plant_hf = float(config.get('plant_hf', 1000.0))
        if self.plant_ua and self.plant_hf not in P5_UA_DIR_W_M2K:
            raise ValueError(f"plant_hf khong co UA theo chieu: {self.plant_hf}")
        if self.plant_ua:
            self._ua_dir_plant = {d: w * self.A_total * self.hx_area_scale for d, w in P5_UA_DIR_W_M2K[self.plant_hf].items()}
        self._ua_guard = {d: w * self.A_total * self.hx_area_scale for d, w in P5_UA_DIR_W_M2K[P5_GUARD_HF].items()}
        self.guard_mode = config.get('guard_mode', None)
        if self.guard_mode not in (None, 'tang', 'sop', 'oracle'):
            raise ValueError(f"guard_mode khong biet: {self.guard_mode}")
        if self.guard_mode in ('tang', 'sop') and not self.obs_sensor:
            raise ValueError("guard_mode 'tang' / 'sop' can obs_sensor (tran tinh tu trang thai uoc luong)")
        if self.guard_mode and self.guard_source == 'true':
            raise ValueError('guard_mode va guard_source khong dung chung')
        gq = config.get('guard_q') or {}
        self.guard_q = {d: (None if gq.get(d) is None else float(gq[d])) for d in ('dis', 'chg')}
        aci = config.get('guard_aci')
        self._aci = None
        if aci:
            if self.guard_mode != 'sop':
                raise ValueError("guard_aci can guard_mode 'sop'")
            at = aci.get('alpha_t') or {}
            self._aci = {'alpha': float(aci['alpha']), 'gamma': float(aci['gamma']),
                         'e': {d: np.sort(np.asarray(aci['scores'][d], dtype=float)) for d in ('dis', 'chg')},
                         'alpha_t': {d: float(at.get(d, aci['alpha'])) for d in ('dis', 'chg')}}
            if min(v.size for v in self._aci['e'].values()) == 0:
                raise ValueError('guard_aci can tap diem khong rong o ca hai chieu')
        self.guard_est = config.get('guard_est', None)
        if self.guard_est not in (None, 'E2'):
            raise ValueError(f"guard_est khong biet: {self.guard_est}")
        if self.guard_est and self.guard_mode != 'sop':
            raise ValueError("guard_est='E2' can guard_mode 'sop'")
        self._t_hx_guard = float('nan')
        self.step_log = bool(config.get('step_log', False))
        self.last_step_log = None
        self._last_pbar = (float('nan'), float('nan'))
        self._est_pbar = (float('nan'), float('nan'))
        self._q_used = {'dis': None, 'chg': None}
        self.obs_dim = OBS_DIM + OBS_ORACLE_EXTRA[self.obs_oracle] + OBS_SENSOR_EXTRA[self.obs_sensor]
        self.frame_stack = config.get('frame_stack', 1)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.obs_dim * self.frame_stack,), dtype=np.float64)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float64)

        self.day_idx = 0
        self.hour_idx = 0
        self.step_count = 0
        if self.obs_sensor:
            self._build_sensor_layer(config)
        self._init_accumulators()

    def _build_twin(self, config):
        twin = PCMModel(
            length=self.cell_thickness, n_nodes=self.pcm_nodes,
            T_init=self.T_init_default, T_amb=config.get('T_amb', 25.0),
            U_amb=0.0, material=self.material,
        )
        mo = config.get('material_overrides') or {}
        if mo:
            for k, v in mo.items():
                if not hasattr(twin, k):
                    raise KeyError(f"material_overrides: PCMModel khong co thuoc tinh '{k}'")
                setattr(twin, k, float(v))
            if 'T_melt' in mo or 'T_freeze' in mo:
                twin.hysteresis.T_melt = twin.T_melt
                twin.hysteresis.T_freeze = twin.T_freeze
            twin._init_grid()
        return twin

    def _build_sensor_layer(self, config):
        """Tang cam bien + UKF; cau hinh cong 1 da dat, tag pcrl-v3-estimator). Tham so DANH DINH lay."""
        import json
        import os
        from ..estimation.estimator import PhaseStateEstimator, nominal_from_env
        from ..estimation.sensors import SensorSuite
        self.sensor_class = config.get('sensor_class', 'A')
        rrep = config.get('sensor_R_rep')
        if rrep is None:
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            rrep = json.load(open(os.path.join(root, 'results', 'v3', 'offline', 'r_rep_calibration.json'),
                                  encoding='utf-8'))['R_rep_degC2']
        self._SensorSuite = SensorSuite
        self._sensor_cfg = dict(config.get('sensor_cfg') or {}, pcm_class=self.sensor_class)
        self._sensor_dropout = config.get('sensor_dropout')
        proto = SensorSuite(0, self._sensor_cfg)
        self._sens_nodes = tuple(int(n) for n in proto.nodes)
        self._est = PhaseStateEstimator(nominal_from_env(self), sensor_nodes=self._sens_nodes,
                                        R_diag=proto.nominal_R_diag(0.0) + np.asarray(rrep, dtype=float),
                                        cfg={'meas_model': 'interp'})
        nom_u = config.get('sensor_nominal_U_tank')
        if nom_u is not None:
            self._est.nom['U_tank'] = float(nom_u)
            self._est.model.U_tank = float(nom_u)
        nom_h = config.get('sensor_nominal_h_eff')
        if nom_h is not None:
            self._est.nom['UA_hx_W_K'] = float(nom_h) * self.pcm_volume * self.n_hx / self.pcm_nodes * self.hx_area_scale
        self.b1_kappa = config.get('guard_b1_kappa')
        self.b1_threshold = config.get('guard_b1_threshold')
        if self.b1_kappa is not None and not self.b1_threshold:
            raise ValueError('B1 can guard_b1_threshold (d*, phan vi 95 % thuc nghiem)')
        self._sens = proto
        self._y_last = None

    def _sensor_reset(self):
        """Dau episode: cam bien moi (bias rut tu RNG cua env — moi episode mot bo bias trong dung sai), UKF ve tien nghiem."""
        self._sens = self._SensorSuite(int(self.np_random.integers(0, 2 ** 31 - 1)), self._sensor_cfg)
        self._est.reset(0.5)
        self._y_last = self._sens.read_pcm(self.pcm.T[list(self._sens_nodes)])
        self._est.observe(self._y_last)

    def _sensor_step(self, P_kW):
        h = self.step_count / self.steps_per_hour
        if self._sensor_dropout and self._sensor_dropout[0] <= h < self._sensor_dropout[1]:
            self._est.step(None, self._sens.read_power(P_kW), self.dt)
            return
        self._y_last = self._sens.read_pcm(self.pcm.T[list(self._sens_nodes)])
        self._est.step(self._y_last, self._sens.read_power(P_kW), self.dt)

    def _projection_limits_est(self):
        """Nhu `_projection_limits` nhung tu trang thai UOC LUONG (lan can B0 o che do cam bien). SoC hieu dung tinh tu."""
        est, m = self._est, self._est.model
        f = est.features()
        H = est.H_hat()
        H_s, H_l = m.band(m.center())
        dV = self.pcm_volume / m.n
        E_band = float(np.min(H_l - H_s)) * self.pcm_volume
        SoC = f['SoC']
        SoC_dis = SoC - float(np.sum(np.maximum(0.0, H - H_l))) * dV / E_band
        SoC_chg = SoC + float(np.sum(np.maximum(0.0, H_s - H))) * dV / E_band
        margin = 2e-3
        a_step_dis = self.P_discharge_max * 1000.0 * self.dt / max(E_band, 1e-9)
        a_step_chg = self.P_charge_max * 1000.0 * self.dt / max(E_band, 1e-9)
        room_dis = max(0.0, SoC_dis - self.soc_min - margin)
        room_chg = max(0.0, self.soc_max - SoC_chg - margin)
        p_dis, p_chg = self._guard_ceilings(f, SoC, E_band)
        dis_max = min(room_dis / a_step_dis, p_dis / max(self.P_discharge_max, 1e-9))
        chg_max = min(room_chg / a_step_chg, p_chg / max(self.P_charge_max, 1e-9))
        if self.b1_kappa is not None:
            inn = est.last_innov
            d = float(np.sqrt(inn['d2'])) if inn is not None else 0.0
            g = 1.0 / (1.0 + self.b1_kappa * max(0.0, d / self.b1_threshold - 1.0))
            self._b1_last_g = g
            dis_max, chg_max = g * min(1.0, dis_max), g * min(1.0, chg_max)
        return dis_max, chg_max, f['T_avg'] <= self.T_min_safe

    def _guard_ceilings(self, f, SoC, E_band):
        """Tran cong suat cua lan can tu trang thai UOC LUONG, kW (P5). guard_mode None -> P_phys cua UKF (L-UA, y het v3)."""
        p_dis, p_chg = f['P_phys_dis'], f['P_phys_chg']
        if self.guard_mode == 'sop':
            nom = self._est.nom
            t_hx = self._t_hx_e2() if self.guard_est == 'E2' else f['T_hx']
            self._t_hx_guard = t_hx
            dT = {'dis': max(0.0, nom['T_return'] - t_hx), 'chg': max(0.0, t_hx - nom['T_chiller'])}
            out = {}
            for d, p_ua in (('dis', p_dis), ('chg', p_chg)):
                q = self._guard_q_now(d)
                self._q_used[d] = q
                out[d] = p_ua if q is None else max(0.0, self._ua_guard[d] / 1000.0 * dT[d] - q)
            p_dis, p_chg = out['dis'], out['chg']
        elif self.guard_mode == 'tang':
            p_dis = min(self.P_discharge_max, E_band / (P5_TANG_HOURS * 3600.0) / 1000.0)
            (s0, g0), (s1, g1) = P5_TANG_CHG
            p_chg = self.P_charge_max * min(1.0, max(0.0, g0 + (g1 - g0) * (SoC - s0) / (s1 - s0)))
        self._est_pbar = (p_dis, p_chg)
        return p_dis, p_chg

    def _t_hx_e2(self):
        """E2: T_hx tu so doc cam bien gan nhat (self._y_last), noi suy tuyen tinh len cac nut 0..pcm_nodes-1, trung binh n_hx nut sat tam."""
        prof = np.interp(np.arange(self.pcm_nodes), np.asarray(self._sens_nodes, dtype=float), np.asarray(self._y_last, dtype=float))
        return float(np.mean(prof[:self.n_hx]))

    def _guard_q_now(self, d):
        if self._aci is None:
            return self.guard_q[d]
        a, e = self._aci['alpha_t'][d], self._aci['e'][d]
        if a <= 0.0:
            return float(e[-1])
        if a >= 1.0:
            return float(e[0])
        k = math.ceil((e.size + 1) * (1.0 - a))
        return float(e[min(max(k, 1), e.size) - 1])

    @property
    def guard_aci_state(self):
        return None if self._aci is None else dict(self._aci['alpha_t'])

    def _guard_limits(self):
        if self.guard_mode == 'oracle' or not (self.obs_sensor and self.guard_source != 'true'):
            lim = self._projection_limits()
            if self.step_log:
                self._last_pbar = (self.P_plant_max('discharge'), self.P_plant_max('charge'))
            return lim
        lim = self._projection_limits_est()
        if self.step_log:
            self._last_pbar = self._est_pbar
        return lim

    def _p5_after_dispatch(self, a, cooling_load, disp):
        """Sau _dispatch, TRUOC pcm.step (trang thai van la trang thai dau buoc). Vi pham DO DUOC (dong ho nang luong): lenh theo chieu d."""
        cmd = {'dis': min(a * self.P_discharge_max, cooling_load) if a > ACTION_DEADBAND else None,
               'chg': abs(a) * self.P_charge_max if a < -ACTION_DEADBAND else None}
        dl = {'dis': disp['P_discharge'], 'chg': disp['P_charge']}
        v = {}
        for d, pm in (('dis', self.P_discharge_max), ('chg', self.P_charge_max)):
            v[d] = None if cmd[d] is None else bool(cmd[d] - dl[d] > EPS_P_FRAC * pm)
            if self._aci is not None and v[d] is not None:
                self._aci['alpha_t'][d] = self._aci['alpha_t'][d] + self._aci['gamma'] * (self._aci['alpha'] - float(v[d]))
        if self.step_log:
            pb = self._last_pbar if self.safety_projection else (float('nan'), float('nan'))
            self.last_step_log = {'a_final': float(a), 'Pbar_dis': float(pb[0]), 'Pbar_chg': float(pb[1]),
                                  'S_dis': self.P_plant_max('discharge'), 'S_chg': self.P_plant_max('charge'),
                                  'P_del_dis': float(dl['dis']), 'P_del_chg': float(dl['chg']), 'load': float(cooling_load),
                                  'v_dis': v['dis'], 'v_chg': v['chg'], 'q_dis': self._q_used['dis'], 'q_chg': self._q_used['chg'],
                                  'T_hx_hat_guard': float(self._t_hx_guard)}

    def _count_pphys_tol(self, a, cooling_load, bypass_deadband=False):
        """P_phys_excess_*_tol: lenh DA THUC THI vuot tran truyen nhiet THAT qua dung sai theo chieu."""
        idx, _vol = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        ua, ua_c = self._ua_plant('dis') / 1000.0, self._ua_plant('chg') / 1000.0
        if a > (0.0 if bypass_deadband else ACTION_DEADBAND):
            d = 'dis'
            ex = min(a * self.P_discharge_max, cooling_load) - ua * max(0.0, self.T_return - T_hx) \
                - EPS_P_FRAC * self.P_discharge_max
        elif a < -ACTION_DEADBAND:
            d = 'chg'
            ex = abs(a) * self.P_charge_max - ua_c * max(0.0, T_hx - self.T_chiller) - EPS_P_FRAC * self.P_charge_max
        else:
            return
        if ex > 0.0:
            self._ptol[d][0] += 1
            self._ptol[d][1] += ex * self.dt / 3600.0

    def _build_residual(self, config):
        return make_residual_source(
            self.residual_source, self.pcm, self.E_char,
            lam_base=self.physics_weight,
            eps_base=config.get('eps_physics', 0.05),
            k_mushy=config.get('k_mushy', 3.0),
            k_hyst=config.get('k_hyst', 1.0),
            model2=config.get('residual_model', None),
        )

    def _init_accumulators(self):
        self.energy_consumed = 0.0
        self.energy_cost = 0.0
        self.co2_kg = 0.0
        self._last_step_cost = 0.0
        self.comfort_violations = 0
        self.comfort_degree_hours = 0.0
        self.tes_violations = 0
        self.soc_out_of_bounds = 0
        self.soc_oob_max_depth = 0.0
        self.soc_oob_integral = 0.0
        self.soc_min_reached = 1.0
        self.soc_max_reached = 0.0
        self.physics_violations = 0.0
        self.energy_balance_error = 0.0
        self.Q_charge_J = 0.0
        self.Q_discharge_J = 0.0
        self.unmet_energy_kWh = 0.0
        self.unmet_peak_kW = 0.0
        self.unmet_steps = 0
        self.n_gap = 0
        self.n_int_actual = 0
        self.E_gap_kWh = 0.0
        self.P_gap_max = 0.0
        self.E_int_actual_kWh = 0.0
        self.P_int_actual_max = 0.0
        self.last_P_gap = 0.0
        self.last_a_raw = 0.0
        self.last_a_soc = 0.0
        self.last_proj_bounds = (-1.0, 1.0)
        self.last_proj_bounds_next = (-1.0, 1.0)
        self.last_r_base = 0.0
        self.last_penalty_raw = 0.0
        self.last_delta_service = 0.0
        self._E_stored_start = self.stored_energy_J()
        self._SoC_start = 1.0 - float(np.mean(self.pcm.phase_fraction))
        self.last_action = 0.0
        self._o1_dir = 0
        self._o1_since = 0
        self.last_unmet = 0.0
        self.last_Q_source = np.zeros(self.pcm.n_nodes)
        self.last_P_thermal = 0.0
        self.peak_grid = 0.0
        self._peak_grid_hour = float('nan')
        self._peak_grid_charging = 0.0
        self._P_charge_peak = 0.0
        self._night_grid = []
        self.grid_power_history = []
        self.T_history = []
        self.SoC_history = []
        self.action_history = []
        self.a_raw_history = []
        self.a_soc_history = []
        self._pphys_exc = _new_pphys_counters()
        self._ovl_hist = []
        self.v_raw = 0.0
        self.v_raw_steps = 0
        self._ptol = {'dis': [0, 0.0], 'chg': [0, 0.0]}
        self._b1_hist = []
        self.cost_history = []
        self.zone_history = []
        self.residual_history = []
        self._last_terms = None
        self._last_residual = None

    def _compute_raw_obs(self):
        if self.obs_sensor:
            SoC = T_avg = T_cold = m_bar = 0.0
        else:
            SoC = 1.0 - float(np.mean(self.pcm.phase_fraction))
            T_avg = float(np.mean(self.pcm.T))
            T_cold = float(self.pcm.T[0])

        hour_angle = 2 * np.pi * (self.step_count / self.steps_per_hour) / 24.0
        current_hour = min(self.hour_idx, 23)
        current_step = min(self.step_count, self.max_steps - 1)
        price = self.prices[self.day_idx, current_step]
        load = self.loads[self.day_idx, current_hour]
        mean_price = float(np.mean(self.prices[self.day_idx])) + 1e-9

        if not self.obs_sensor:
            f = self.pcm.phase_fraction
            m_bar = float(np.mean(4.0 * f * (1.0 - f)))

        obs = np.array([
            SoC, T_avg, T_cold,
            np.sin(hour_angle), np.cos(hour_angle),
            price / 10000.0, load / self.P_max,
            self.last_action,
            (mean_price - price) / mean_price,
            self.zone.T_zone - self.zone.T_set,
            m_bar,
            self.last_unmet / self.P_max,
        ], dtype=np.float64)

        if self.domain_randomization:
            sigma = self.dr_ranges.get('obs_noise', 0.0)
            if sigma > 0:
                noise = np.zeros(OBS_DIM)
                noise[[0, 1, 2, 5, 6, 8, 9, 11]] = self.np_random.normal(0, sigma, 8)
                noise[1] *= 10.0
                noise[2] *= 10.0
                noise[9] *= 5.0
                obs = obs + noise
        if self.obs_sensor:
            f = self._est.features()
            obs[0], obs[1], obs[2] = f['SoC'], f['T_avg'], float(self._y_last[0])
            obs[9] = self._sens.read_zone(self.zone.T_zone) - self.zone.T_set
            obs[10] = f['m_bar']
            if self.obs_sensor != 'O0':
                obs = np.concatenate([obs, self._o1_sensor_features(f)])
        if self.obs_oracle == 'bounds':
            dis_max, chg_max, cold_block = self._projection_limits()
            a_lo = 0.0 if cold_block else -min(1.0, chg_max)
            obs = np.concatenate([obs, [a_lo, min(1.0, dis_max)]])
        elif self.obs_oracle in ('O1a', 'O1b', 'O1c'):
            obs = np.concatenate([obs, self._o1_features()])
        return obs

    def _o1_sensor_features(self, f):
        """O1a/b/c o che do cam bien: nhiet do DO DUOC tai nut 0, 3, 5 (co bias/nhieu), gradient; O1b + chieu/thoi gian; O1c +."""
        pos = [self._sens_nodes.index(n) for n in self.o1_nodes]
        Ts = self._y_last[pos]
        out = [Ts[0], Ts[1], Ts[2], Ts[1] - Ts[0], Ts[2] - Ts[1]]
        if self.obs_sensor in ('O1b', 'O1c'):
            out += [float(self._o1_dir), self._o1_since * self.dt / 3600.0]
        if self.obs_sensor == 'O1c':
            out += [f['P_phys_dis'] / max(self.P_discharge_max, 1e-9), f['P_phys_chg'] / max(self.P_charge_max, 1e-9)]
        return np.array(out, dtype=np.float64)

    def _o1_features(self):
        """O1a: T tai 3 vi tri cam bien vung HX + 2 gradient; O1b: + chieu nap/xa gan nhat, thoi gian tu lan doi."""
        n = list(self.o1_nodes)
        Ts = self.pcm.T[n]
        f = [Ts[0], Ts[1], Ts[2], Ts[1] - Ts[0], Ts[2] - Ts[1]]
        if self.obs_oracle in ('O1b', 'O1c'):
            f += [float(self._o1_dir), self._o1_since * self.dt / 3600.0]
        if self.obs_oracle == 'O1c':
            T_hx = float(np.mean(np.interp(np.arange(self.n_hx), n, Ts)))
            _idx, vol_hx = self._hx_geometry()
            ua = self._h_eff_nom * vol_hx * self.hx_area_scale / 1000.0
            f += [ua * max(0.0, self.T_return - T_hx) / max(self.P_discharge_max, 1e-9),
                  ua * max(0.0, T_hx - self.T_chiller) / max(self.P_charge_max, 1e-9)]
        return np.array(f, dtype=np.float64)

    def _get_obs(self):
        if self.frame_stack <= 1:
            return self._compute_raw_obs()
        return np.concatenate(list(self._obs_buffer))

    def _get_info(self):
        SoC = 1.0 - float(np.mean(self.pcm.phase_fraction))
        return {
            'SoC': SoC,
            'T_avg': float(np.mean(self.pcm.T)),
            'T_zone': self.zone.T_zone,
            'comfort_excess': self.zone.comfort_excess(),
            'energy_cost': self.energy_cost,
            'soc_value_change': self.soc_value_change,
            'total_cost_adj': self.energy_cost - self.soc_value_change,
            'step_cost': self._last_step_cost,
            'co2_kg': self.co2_kg,
            'comfort_violations': self.comfort_violations,
            'comfort_degree_hours': self.comfort_degree_hours,
            'tes_violations': self.tes_violations,
            'soc_out_of_bounds': self.soc_out_of_bounds,
            'physics_violations': self.physics_violations,
            'energy_balance_error': self.energy_balance_error,
            'eta_TES': self.eta_TES,
            'Q_charge_kWh': self.Q_charge_J / 3.6e6,
            'Q_discharge_kWh': self.Q_discharge_J / 3.6e6,
            'unmet_kWh': self.unmet_energy_kWh,
            'unmet': self.last_unmet,
            'P_gap': self.last_P_gap,
            'a_raw': self.last_a_raw,
            'a_soc': self.last_a_soc,
            'a_effective': self.last_action,
            'a_lo': self.last_proj_bounds[0],
            'a_hi': self.last_proj_bounds[1],
            'a_lo_next': self.last_proj_bounds_next[0],
            'a_hi_next': self.last_proj_bounds_next[1],
            'r_base': self.last_r_base,
            'penalty_raw': self.last_penalty_raw,
            'delta_a_service': self.last_delta_service,
            'grid_power': self.grid_power_history[-1] if self.grid_power_history else 0.0,
            'peak_grid': self.peak_grid,
            'hour': self.hour_idx,
            'reward_terms': self._last_terms,
            'residual': self._last_residual,
        }

    @property
    def weekday(self):
        """Thu trong tuan cua ngay dang mo phong (0=Mon..6=Sun), theo lich nguon tai."""
        return int(self.weekdays[self.day_idx])

    @property
    def soc_value_change(self):
        """VND: tai san SoC tang (+) / giam (-) so voi dau ky, dinh gia o gia thap diem."""
        soc_now = 1.0 - float(np.mean(self.pcm.phase_fraction))
        return (soc_now - self._SoC_start) * getattr(self, 'soc_value_per_unit', 0.0)

    def stored_energy_J(self):
        return float(np.sum(self.pcm.H) * self.pcm.dx) * self.A_total

    @property
    def eta_TES(self):
        depleted = max(0.0, self.stored_energy_J() - self._E_stored_start)
        denom = self.Q_charge_J + depleted
        if denom <= 1e-6:
            return float('nan')
        return self.Q_discharge_J / denom

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if 'day' in options:
            self.day_idx = int(options['day']) % len(self.prices)
        else:
            self.day_idx = int(self.np_random.integers(0, len(self.prices)))

        if self.domain_randomization:
            r = self.dr_ranges
            self.h_eff = self._h_eff_nom * self.np_random.uniform(1 - r['h_eff'], 1 + r['h_eff'])
            k_cop = self.np_random.uniform(1 - r['COP'], 1 + r['COP'])
            self.COP_direct, self.COP_charge = self._COP_nom * k_cop, self._COP_charge_nom * k_cop
            self.COP = self.COP_direct
            self.pcm.U_amb = self._U_amb_nom * self.np_random.uniform(1 - r['U_amb'], 1 + r['U_amb'])
        else:
            self.h_eff, self.COP_direct, self.COP_charge = self._h_eff_nom, self._COP_nom, self._COP_charge_nom
            self.COP = self.COP_direct
            self.pcm.U_amb = self._U_amb_nom

        if 'T_init' in options:
            T0 = float(options['T_init'])
        elif self.domain_randomization:
            T0 = self.np_random.uniform(*self.dr_ranges['T_init'])
        else:
            T0 = self.T_init_default + self.np_random.normal(0, 1.0)

        self.hour_idx = 0
        self.step_count = 0
        self.pcm.reset(T_init=T0)
        self.pcm.hysteresis.reset(self.pcm.n_nodes)
        soc0 = options.get('SoC_init', self.soc_init)
        if isinstance(soc0, str) and soc0 == 'random':
            soc0 = float(self.np_random.uniform(self.soc_min, self.soc_max))
        if soc0 is not None:
            self._set_soc_state(float(soc0))
        self.zone.reset(options.get('T_zone', None))
        if self.obs_sensor:
            self._sensor_reset()

        E_lat_kWh = self._band_energy_J() / 3.6e6
        self.soc_value_per_unit = E_lat_kWh / self.COP_charge * float(np.min(self.prices[self.day_idx]))

        self._init_accumulators()
        self.reward_model.set_reference(
            self.prices[self.day_idx], self.loads[self.day_idx],
            self.dt, self.max_steps)

        self.peak_grid = 0.0
        self._peak_grid_hour = float('nan')
        self._peak_grid_charging = 0.0
        self._P_charge_peak = 0.0
        self._night_grid = []
        self.grid_power_history = [0.0]
        self.T_history = [float(np.mean(self.pcm.T))]
        self.SoC_history = [1.0 - float(np.mean(self.pcm.phase_fraction))]
        self.action_history = [0.0]
        self.a_raw_history = []
        self.a_soc_history = []
        self._pphys_exc = _new_pphys_counters()
        self._ovl_hist = []
        self.cost_history = [0.0]
        self.zone_history = [self.zone.T_zone]

        if self.frame_stack > 1:
            init_raw = self._compute_raw_obs()
            self._obs_buffer = deque([init_raw.copy() for _ in range(self.frame_stack)],
                                     maxlen=self.frame_stack)
        return self._get_obs(), self._get_info()

    def _set_soc_state(self, soc):
        """Dat trang thai twin sao cho SoC = 1 - mean(f) = soc, f dong deu, tren nhanh can bang."""
        pcm = self.pcm
        soc = float(np.clip(soc, 0.0, 1.0))
        f = 1.0 - soc
        n = pcm.n_nodes
        pcm.hysteresis.reset(n)
        pcm.hysteresis.melting[:] = soc > 0
        if hasattr(pcm, 'model3d'):
            m3 = pcm.model3d
            H_s, H_l = m3._band_H()
            H = np.full(m3.shape, H_s + f * (H_l - H_s))
            m3.energy = H
            m3.T = m3._temperature_from_H(H)
            m3.liquid_fraction = m3._liquid_fraction_from_H(H)
            return
        Tc = pcm.hysteresis.center()
        H_s, H_l = pcm._band_enthalpy(Tc)
        pcm.H = H_s + f * (H_l - H_s)
        pcm.phase_fraction = pcm._get_phase_fraction(pcm.H, Tc)
        pcm.T = pcm._H_to_T(pcm.H, Tc)
        pcm.H_init = pcm.H.copy()

    def _hx_geometry(self):
        return slice(0, self.n_hx), self.volume * self.n_hx / self.pcm.n_nodes

    def UA_hx(self):
        """Do dan trao doi nhiet hieu dung cua vung HX, W/K."""
        _, vol_hx = self._hx_geometry()
        return self.h_eff * vol_hx * self.hx_area_scale

    def _ua_plant(self, d):
        """UA cua PLANT theo chieu, W/K: mac dinh = UA_hx() (y het v3); 'p1_dir' = UA_dir,d * A * hx_area_scale (P5)."""
        if self.plant_ua is None:
            return self.UA_hx()
        return self._ua_dir_plant[d]

    def P_plant_max(self, mode='discharge'):
        """Tran cong suat cap THAT cua plant o trang thai hien tai, kW (= P_phys_max khi plant_ua = None)."""
        idx, _ = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        if mode == 'discharge':
            return self._ua_plant('dis') * max(0.0, self.T_return - T_hx) / 1000.0
        return self._ua_plant('chg') * max(0.0, T_hx - self.T_chiller) / 1000.0

    def P_phys_max(self, mode='discharge'):
        """Tran cong suat do TRAO DOI NHIET o trang thai hien tai, kW (chua xet tran thiet bi)."""
        idx, _ = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        dT = (self.T_return - T_hx) if mode == 'discharge' else (T_hx - self.T_chiller)
        return self.UA_hx() * max(0.0, dT) / 1000.0

    def _ambient_source(self):
        T_mean = float(np.mean(self.pcm.T))
        q_W = self.U_tank * self.tank_area_outer * (self.pcm.T_amb - T_mean)
        return q_W / max(self.pcm_volume, 1e-12)

    def _hx_source(self, P_kW):
        idx, vol_hx = self._hx_geometry()
        Q = np.zeros(self.pcm.n_nodes)
        Q[idx] = P_kW * 1000.0 / max(vol_hx, 1e-12)
        return Q

    def _discharge_power(self, action_val, cooling_load, bypass_deadband=False):
        """Cong suat xa ma `action_val` SE cho ra — cung cong thuc voi `_dispatch`, khong tac dung phu."""
        if action_val <= (0.0 if bypass_deadband else ACTION_DEADBAND):
            return 0.0
        idx, _vol = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        P_phys = self._ua_plant('dis') * max(0.0, self.T_return - T_hx) / 1000.0
        return float(min(action_val * self.P_discharge_max, P_phys, cooling_load))

    def _count_v_raw(self, a_raw, proj_limits=None):
        """V_raw: khoang cach cua lenh THO toi khoang kha thi THAT [a_lo, a_hi] (cung cong thuc phep."""
        dis_max, chg_max, cold_block = proj_limits or self._projection_limits()
        a_lo = 0.0 if cold_block else -min(1.0, chg_max)
        a_hi = min(1.0, dis_max)
        d = max(0.0, a_lo - a_raw, a_raw - a_hi)
        if d > 1e-9:
            self.v_raw += d * self.dt / 3600.0
            self.v_raw_steps += 1

    def _count_pphys_excess(self, a_raw, a_soc, cooling_load):
        """Phuong an B: lenh vuot TRAN TRUYEN NHIET P_phys — chi ghi chep."""
        idx, _vol = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        p_dis = self._ua_plant('dis') / 1000.0 * max(0.0, self.T_return - T_hx)
        p_chg = self._ua_plant('chg') / 1000.0 * max(0.0, T_hx - self.T_chiller)
        for tag, a in (('raw', a_raw), ('proj', a_soc)):
            if a > ACTION_DEADBAND:
                d, excess = 'dis', min(a * self.P_discharge_max, cooling_load) - p_dis
            elif a < -ACTION_DEADBAND:
                d, excess = 'chg', abs(a) * self.P_charge_max - p_chg
            else:
                continue
            if excess > 1e-9:
                c = self._pphys_exc[tag][d]
                c[0] += 1
                c[1] += excess * self.dt / 3600.0
                c[2] = max(c[2], excess)

    def _dispatch(self, action_val, cooling_load, bypass_deadband=False):
        idx, vol_hx = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))
        out = {'P_charge': 0.0, 'P_discharge': 0.0}

        grid_charge = 0.0
        if action_val < -ACTION_DEADBAND:
            P_phys = self._ua_plant('chg') * max(0.0, T_hx - self.T_chiller) / 1000.0
            if self.plant_topology == 'dedicated_ice':
                direct = min(cooling_load, self.P_chiller_max)
                P_charge = min(abs(action_val) * self.P_charge_max, P_phys)
                grid_direct = direct / self.COP_direct
                grid_charge = P_charge / self.COP_charge
            else:
                cap_ice = self.P_chiller_max * self.chiller_ice_factor
                direct = min(cooling_load, cap_ice)
                headroom = max(0.0, cap_ice - direct)
                P_charge = min(abs(action_val) * self.P_charge_max, P_phys, headroom)
                grid_direct = 0.0
                grid_charge = (direct + P_charge) / self.COP_charge
            out['P_charge'] = P_charge
            out['Q_source'] = self._hx_source(-P_charge) + self._ambient_source()
            chiller_thermal = direct + P_charge
            delivered = direct
        elif action_val > (0.0 if bypass_deadband else ACTION_DEADBAND):
            P_phys = self._ua_plant('dis') * max(0.0, self.T_return - T_hx) / 1000.0
            P_discharge = min(action_val * self.P_discharge_max, P_phys, cooling_load)
            out['P_discharge'] = P_discharge
            out['Q_source'] = self._hx_source(P_discharge) + self._ambient_source()
            direct = min(max(0.0, cooling_load - P_discharge), self.P_chiller_max)
            chiller_thermal = direct
            delivered = P_discharge + direct
            grid_direct = direct / self.COP_direct
        else:
            out['Q_source'] = np.full(self.pcm.n_nodes, self._ambient_source())
            direct = min(cooling_load, self.P_chiller_max)
            chiller_thermal = direct
            delivered = direct
            grid_direct = direct / self.COP_direct

        out['chiller_thermal'] = chiller_thermal
        out['delivered'] = delivered
        out['unmet'] = max(0.0, cooling_load - delivered)
        out['grid_power'] = grid_direct + grid_charge
        out['grid_charge'] = grid_charge
        return out

    def step(self, action):
        action_val = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        prev_action = self.last_action

        SoC_now = 1.0 - float(np.mean(self.pcm.phase_fraction))
        phase_before = self.pcm.phase_fraction.copy()

        a_raw = action_val
        proj_limits = self._guard_limits() if self.safety_projection else None
        self.last_proj_bounds = self.projection_bounds(proj_limits)
        if self.diag_unmet:
            self._diag_pre = {'soc_true': SoC_now,
                              'soc_hat': float(self._est.features()['SoC']) if self.obs_sensor else None,
                              'dis_max_lan_can': None if proj_limits is None else float(proj_limits[0]),
                              'dis_max_that': float(self._projection_limits()[0])}
        if self.safety_projection:
            action_val = self._project_action(action_val, SoC_now, proj_limits)
        a_soc = action_val

        current_hour = min(self.hour_idx, 23)
        current_step = min(self.step_count, self.max_steps - 1)
        cooling_load = float(self.loads[self.day_idx, current_hour])
        price = float(self.prices[self.day_idx, current_step])
        ef = float(self.emissions[self.day_idx, current_step])
        self._count_pphys_excess(a_raw, a_soc, cooling_load)
        self._count_v_raw(a_raw, None if self.obs_sensor else proj_limits)
        if self.obs_sensor and getattr(self, 'b1_kappa', None) is not None:
            g = getattr(self, '_b1_last_g', 1.0)
            self._b1_hist.append(g)

        p_dis_policy = self._discharge_power(a_soc, cooling_load)
        p_gap = 0.0
        supervisor_on = False
        if self.service_supervisor:
            p_req = max(0.0, cooling_load - self.P_chiller_max)
            p_gap = max(0.0, p_req - p_dis_policy)
            if p_gap > 1e-9:
                supervisor_on = True
                a_need = min(1.0, p_req / max(self.P_discharge_max, 1e-9))
                a_service = max(a_soc, a_need)
                if self.safety_projection:
                    a_service = self._project_action(a_service, SoC_now, proj_limits)
                action_val = a_service
        self.last_action = action_val
        d = 1 if action_val > ACTION_DEADBAND else (-1 if action_val < -ACTION_DEADBAND else 0)
        if d != 0 and d != self._o1_dir:
            self._o1_dir, self._o1_since = d, 0
        else:
            self._o1_since += 1
        self.last_a_raw = a_raw
        self.last_a_soc = a_soc
        self.last_delta_service = action_val - a_soc
        self.last_P_gap = p_gap
        if p_gap > 1e-9:
            self.n_gap += 1
            self.E_gap_kWh += p_gap * self.dt / 3600.0
            self.P_gap_max = max(self.P_gap_max, p_gap)

        self._count_pphys_tol(action_val, cooling_load, bypass_deadband=supervisor_on)
        disp = self._dispatch(action_val, cooling_load, bypass_deadband=supervisor_on)
        if self.step_log or self._aci is not None:
            self._p5_after_dispatch(action_val, cooling_load, disp)
        p_int_actual = max(0.0, disp['P_discharge'] - p_dis_policy)
        if p_int_actual > 1e-9:
            self.n_int_actual += 1
            self.E_int_actual_kWh += p_int_actual * self.dt / 3600.0
            self.P_int_actual_max = max(self.P_int_actual_max, p_int_actual)
        Q_source = disp['Q_source']
        self.last_Q_source = Q_source
        self.last_P_thermal = disp['P_charge'] + disp['P_discharge']

        H_before = self.pcm.H.copy()
        T_new, SoC = self.pcm.step(Q_source, self.dt)
        if self.obs_sensor:
            self._sensor_step(float(disp['P_discharge']) - float(disp['P_charge']))
        H_after = self.pcm.H.copy()

        residual_penalty = 0.0
        penalty_raw = 0.0
        res = None
        if self.residual is not None and self.record_penalty_raw:
            P_dir = self.P_discharge_max if action_val > 0 else self.P_charge_max
            E_commanded = action_val * P_dir * 1000.0 / max(self.A_total, 1e-12) * self.dt
            res = self.residual.compute(
                H_before, H_after, Q_source, self.dt,
                phase_fraction_before=phase_before,
                lam_base=1.0,
                E_commanded=E_commanded)
            penalty_raw = res['penalty']
            res['lam_eff'] = self.physics_weight * res['lam_eff']
            res['penalty'] = res['lam_eff'] * res['r_hat'] ** 2
            residual_penalty = res['penalty']
            if self.physics_weight > 0:
                self.physics_violations += abs(res['r_hat'])
                self.residual_history.append(res['r_hat'])
        elif self.residual is not None and self.physics_weight > 0:
            penalty_raw = float('nan')
            P_dir = self.P_discharge_max if action_val > 0 else self.P_charge_max
            E_commanded = action_val * P_dir * 1000.0 / max(self.A_total, 1e-12) * self.dt
            res = self.residual.compute(
                H_before, H_after, Q_source, self.dt,
                phase_fraction_before=phase_before,
                lam_base=self.physics_weight,
                E_commanded=E_commanded)
            residual_penalty = res['penalty']
            self.physics_violations += abs(res['r_hat'])
            self.residual_history.append(res['r_hat'])
        self._last_residual = None if res is None else {
            k: res[k] for k in ('r_total', 'r_hat', 'lam_eff', 'eps_eff', 'm_bar', 'g_mushy',
                                'SoC_model2') if k in res}

        dE_actual = float(np.sum(H_after - H_before) * self.pcm.dx)
        dE_expected = self.dt * float(np.sum(Q_source) * self.pcm.dx)
        self.energy_balance_error += abs(dE_actual - dE_expected)

        self.zone.step(disp['unmet'], self.dt)
        comfort_excess = self.zone.comfort_excess()
        if comfort_excess > 1e-6:
            self.comfort_violations += 1
            self.comfort_degree_hours += comfort_excess * self.dt / 3600.0

        self.step_count += 1
        self.hour_idx = self.step_count // self.steps_per_hour

        grid_power = disp['grid_power']
        elec = grid_power * self.dt / 3600.0
        cost = elec * price
        self.energy_consumed += elec
        self.energy_cost += cost
        self.co2_kg += elec * ef
        self._last_step_cost = cost
        if grid_power > self.peak_grid:
            self.peak_grid = grid_power
            self._peak_grid_hour = self.step_count / self.steps_per_hour
        if disp['P_charge'] > 0:
            self._peak_grid_charging = max(self._peak_grid_charging, grid_power)
            self._P_charge_peak = max(self._P_charge_peak, disp['P_charge'])
        if self.step_count <= 6 * self.steps_per_hour:
            self._night_grid.append(grid_power)

        self.Q_charge_J += disp['P_charge'] * 1000.0 * self.dt
        self.Q_discharge_J += disp['P_discharge'] * 1000.0 * self.dt
        self.unmet_energy_kWh += disp['unmet'] * self.dt / 3600.0
        self.last_unmet = disp['unmet']
        if self.diag_unmet and disp['unmet'] > 1e-9:
            import json as _json
            with open(self.diag_unmet_path, 'a', encoding='utf-8') as _fp:
                _fp.write(_json.dumps({'day': int(self.day_idx), 'step': int(self.step_count), **self._diag_pre,
                                       'a_sau_chieu': float(a_soc), 'a_sau_supervisor': float(action_val),
                                       'P_gap_kW': float(p_gap), 'unmet_kW': float(disp['unmet']),
                                       'obs_sensor': self.obs_sensor, 'guard_source': self.guard_source}) + '\n')
        if disp['unmet'] > 1e-9:
            self.unmet_peak_kW = max(self.unmet_peak_kW, float(disp['unmet']))
            self.unmet_steps += 1

        if ((SoC < self.soc_min and action_val > ACTION_DEADBAND)
                or (SoC > self.soc_max and action_val < -ACTION_DEADBAND)):
            self.tes_violations += 1
        depth = max(0.0, self.soc_min - SoC, SoC - self.soc_max)
        if depth > 0.0:
            self.soc_out_of_bounds += 1
            self.soc_oob_max_depth = max(self.soc_oob_max_depth, depth)
            self.soc_oob_integral += depth * self.dt / 3600.0
        self.soc_min_reached = min(self.soc_min_reached, SoC)
        self.soc_max_reached = max(self.soc_max_reached, SoC)

        mean_price = float(np.mean(self.prices[self.day_idx])) + 1e-9
        soc_value_delta = (SoC - SoC_now) * self.soc_value_per_unit
        reward, terms = self.reward_model.terms(
            elec_cost=cost, comfort_excess=comfort_excess, grid_power=grid_power,
            action=action_val, prev_action=prev_action,
            residual_penalty=residual_penalty,
            price_dev=(mean_price - price) / mean_price, soc=SoC_now,
            soc_value_delta=soc_value_delta,
            p_int_hat=p_gap / max(self.P_discharge_max, 1e-9),
            p_unmet_hat=disp['unmet'] / max(self.P_discharge_max, 1e-9))
        self.last_r_base = reward + terms['phys']
        self.last_penalty_raw = penalty_raw
        terms.update({'grid_power': grid_power, 'cooling_load': cooling_load,
                      'unmet': disp['unmet'], 'action': action_val,
                      'P_gap': p_gap, 'a_raw': a_raw, 'a_soc': a_soc})
        self._last_terms = terms

        self.T_history.append(float(np.mean(T_new)))
        self.SoC_history.append(SoC)
        self.action_history.append(action_val)
        self.a_raw_history.append(a_raw)
        self.a_soc_history.append(a_soc)
        self.grid_power_history.append(grid_power)
        self.cost_history.append(cost)
        self.zone_history.append(self.zone.T_zone)
        self._ovl_hist.append((max(0.0, cooling_load - self.P_chiller_max),
                               float(disp['P_charge']),
                               float(disp['grid_charge']) * self.dt / 3600.0 * price))

        if self.frame_stack > 1:
            self._obs_buffer.append(self._compute_raw_obs())

        self.last_proj_bounds_next = self.projection_bounds()

        terminated = self.step_count >= self.max_steps
        return self._get_obs(), reward, terminated, False, self._get_info()

    def _band_energy_J(self):
        H_s, H_l = self.pcm._band_enthalpy(self.pcm.hysteresis.center())
        return float(np.min(H_l - H_s)) * self.pcm_volume

    def _soc_effective(self):
        """SoC sau khi be tu can bang noi bo (bao thu)."""
        pcm = self.pcm
        H_s, H_l = pcm._band_enthalpy(pcm.hysteresis.center())
        E_band = self._band_energy_J()
        dV = pcm.dx * self.A_total
        superheat = float(np.sum(np.maximum(0.0, pcm.H - H_l))) * dV
        subcool = float(np.sum(np.maximum(0.0, H_s - pcm.H))) * dV
        SoC = 1.0 - float(np.mean(pcm.phase_fraction))
        return SoC - superheat / E_band, SoC + subcool / E_band

    def _projection_limits(self):
        """Gioi han cua phep chieu kha thi tai trang thai HIEN TAI (PCRL v2."""
        T_avg = float(np.mean(self.pcm.T))
        idx, vol_hx = self._hx_geometry()
        T_hx = float(np.mean(self.pcm.T[idx]))

        SoC_dis, SoC_chg = self._soc_effective()
        E_band = self._band_energy_J()
        margin = 2e-3
        a_step_dis = self.P_discharge_max * 1000.0 * self.dt / max(E_band, 1e-9)
        a_step_chg = self.P_charge_max * 1000.0 * self.dt / max(E_band, 1e-9)
        room_dis = max(0.0, SoC_dis - self.soc_min - margin)
        room_chg = max(0.0, self.soc_max - SoC_chg - margin)
        P_phys_chg = self._ua_plant('chg') * max(0.0, T_hx - self.T_chiller) / 1000.0
        P_phys_dis = self._ua_plant('dis') * max(0.0, self.T_return - T_hx) / 1000.0
        dis_max = min(room_dis / a_step_dis, P_phys_dis / max(self.P_discharge_max, 1e-9))
        chg_max = min(room_chg / a_step_chg, P_phys_chg / max(self.P_charge_max, 1e-9))
        return dis_max, chg_max, T_avg <= self.T_min_safe

    def projection_bounds(self, limits=None):
        """Khoang [a_lo, a_hi] cua phep chieu o buoc nay; [-1, 1] khi chieu tat."""
        if not self.safety_projection:
            return -1.0, 1.0
        dis_max, chg_max, cold_block = limits or self._guard_limits()
        a_lo = 0.0 if cold_block else -min(1.0, chg_max)
        return a_lo, min(1.0, dis_max)

    def _project_action(self, a, SoC, limits=None):
        a = float(np.clip(a, -1.0, 1.0))
        dis_max, chg_max, cold_block = limits or self._guard_limits()
        if a > 0:
            a = min(a, dis_max)
        elif a < 0:
            a = -min(abs(a), chg_max)
            if a < 0 and cold_block:
                a = 0.0

        if self.uncertainty_gate and hasattr(self.residual, 'model2'):
            model2 = self.residual.model2
            if hasattr(model2, 'sigma2_scalar'):
                Q_probe = self._hx_source(a * self.P_max)
                s2 = model2.sigma2_scalar(self.pcm.H, Q_probe, self.dt,
                                          self.E_char, self.pcm.dx)
                if model2.is_out_of_confidence(s2):
                    a *= self.uncertainty_shrink
        return float(np.clip(a, -1.0, 1.0))

    def set_physics_weight(self, w):
        self.physics_weight = float(w)
        if self.residual is not None:
            self.residual.lam_base = float(w)

    def set_comfort_weight(self, w):
        self.reward_model.w_c = float(w)

    def current_eps_physics(self):
        if self.residual is None:
            return float('inf')
        return self.residual.eps_of_phi(self.pcm.phase_fraction)

    def episode_metrics(self):
        svc = float(self.soc_value_change)
        return {
            'total_cost': float(self.energy_cost),
            'soc_value_change': svc,
            'total_cost_adj': float(self.energy_cost) - svc,
            'soc_value_per_unit': float(getattr(self, 'soc_value_per_unit', 0.0)),
            'energy_kWh': float(self.energy_consumed),
            'co2_kg': float(self.co2_kg),
            'peak_grid': float(self.peak_grid),
            'peak_grid_hour': float(self._peak_grid_hour),
            'peak_grid_while_charging': float(self._peak_grid_charging),
            'P_charge_max_used': float(self._P_charge_peak),
            'night_grid_mean': float(np.mean(self._night_grid)) if self._night_grid else 0.0,
            'COP_direct': float(self.COP_direct), 'COP_charge': float(self.COP_charge),
            'eta_TES': float(self.eta_TES) if self.Q_charge_J > 1e-6 else float('nan'),
            'Q_charge_kWh': self.Q_charge_J / 3.6e6,
            'Q_discharge_kWh': self.Q_discharge_J / 3.6e6,
            'n_nucleation_self': int(getattr(self.pcm.hysteresis, 'n_nucleation_self', 0)),
            'n_nucleation_neighbor': int(getattr(self.pcm.hysteresis, 'n_nucleation_neighbor', 0)),
            'T_nuc': float(self.pcm.hysteresis.T_freeze + getattr(self.pcm, 'T_range', 0.0)),
            'T_freeze_used': float(self.pcm.hysteresis.T_freeze),
            'comfort_violations': int(self.comfort_violations),
            'comfort_degree_hours': float(self.comfort_degree_hours),
            'unmet_kWh': float(self.unmet_energy_kWh),
            'unmet_peak_kW': float(self.unmet_peak_kW),
            'unmet_hours': float(self.unmet_steps * self.dt / 3600.0),
            'n_gap': int(self.n_gap),
            'n_intervention_actual': int(self.n_int_actual),
            'E_gap_kWh': float(self.E_gap_kWh),
            'P_gap_max': float(self.P_gap_max),
            'E_int_actual_kWh': float(self.E_int_actual_kWh),
            'P_int_actual_max': float(self.P_int_actual_max),
            'service_supervisor': bool(self.service_supervisor),
            'tes_violations': int(self.tes_violations),
            'soc_out_of_bounds': int(self.soc_out_of_bounds),
            'soc_oob_hours': float(self.soc_out_of_bounds * self.dt / 3600.0),
            'soc_oob_max_depth': float(self.soc_oob_max_depth),
            'soc_oob_integral': float(self.soc_oob_integral),
            'soc_min_reached': float(self.soc_min_reached),
            'soc_max_reached': float(self.soc_max_reached),
            'physics_violations': float(self.physics_violations / max(self.step_count, 1)),
            'physics_violations_cum': float(self.physics_violations),
            'energy_balance_error': float(self.energy_balance_error),
            'energy_balance_rel': float(self.energy_balance_error
                                        / max(self.step_count * self.E_char, 1e-9)),
            'avg_SoC': float(np.mean(self.SoC_history)) if self.SoC_history else float('nan'),
            'SoC_start': float(self._SoC_start),
            'SoC_end': float(self.SoC_history[-1]) if self.SoC_history else float('nan'),
            'action_std': float(np.std(self.action_history)) if self.action_history else 0.0,
            'a_raw_std': float(np.std(self.a_raw_history)) if self.a_raw_history else 0.0,
            'a_eff_std': float(np.std(self.action_history)) if self.action_history else 0.0,
            'proj_frac': _proj_frac(self.a_raw_history, self.a_soc_history),
            'proj_mean_abs': _proj_mean_abs(self.a_raw_history, self.a_soc_history),
            'proj_max_abs': _proj_max_abs(self.a_raw_history, self.a_soc_history),
            'v_raw': float(getattr(self, 'v_raw', 0.0)),
            'v_raw_steps': float(getattr(self, 'v_raw_steps', 0)),
            **_ptol_metrics(getattr(self, '_ptol', None) or {'dis': [0, 0.0], 'chg': [0, 0.0]}),
            'b1_tighten_mean': float(1.0 - np.mean(self._b1_hist)) if getattr(self, '_b1_hist', None) else 0.0,
            'b1_abnormal_frac': float(np.mean(np.array(self._b1_hist) < 1.0)) if getattr(self, '_b1_hist', None) else 0.0,
            **_pphys_metrics(getattr(self, '_pphys_exc', None) or _new_pphys_counters()),
            **self._overload_metrics(),
        }

    def _overload_metrics(self):
        """Hanh vi DU PHONG quanh su kien tai vuot tran chiller. Chi doc lich su."""
        h = getattr(self, '_ovl_hist', None) or []
        nan = float('nan')
        dt_h = self.dt / 3600.0
        E_band_kWh = self._band_energy_J() / 3.6e6
        soc_end = self.SoC_history[-1] if self.SoC_history else nan
        out = {
            'charge_cost_VND': float(sum(x[2] for x in h)),
            'reserve_end_kWh': float(max(0.0, soc_end - self.soc_min) * E_band_kWh),
            'soc_end': float(soc_end),
        }
        over = [i for i, x in enumerate(h) if x[0] > 1e-9]
        if not over:
            out.update({'ovl_day': 0.0, 'ovl_E_need_kWh': 0.0, 'ovl_onset_hour': nan,
                        'ovl_soc_onset': nan, 'ovl_reserve_onset_kWh': nan,
                        'ovl_reserve_ratio': nan, 'ovl_E_charge_pre_kWh': nan})
            return out
        t0 = over[0]
        E_need = float(sum(x[0] for x in h) * dt_h)
        soc0 = float(self.SoC_history[t0])
        reserve = max(0.0, soc0 - self.soc_min) * E_band_kWh
        lo = max(0, t0 - 13 * self.steps_per_hour)
        hi = max(0, t0 - 6 * self.steps_per_hour)
        out.update({
            'ovl_day': 1.0, 'ovl_E_need_kWh': E_need,
            'ovl_onset_hour': t0 / self.steps_per_hour,
            'ovl_soc_onset': soc0, 'ovl_reserve_onset_kWh': float(reserve),
            'ovl_reserve_ratio': float(reserve / E_need) if E_need > 0 else nan,
            'ovl_E_charge_pre_kWh': float(sum(x[1] for x in h[lo:hi]) * dt_h),
        })
        return out

    def render(self):
        pass

    def close(self):
        pass


def _ptol_metrics(c):
    return {'p_phys_excess_kWh_tol': float(c['dis'][1] + c['chg'][1]),
            'p_phys_excess_steps_tol': float(c['dis'][0] + c['chg'][0]),
            'p_phys_excess_kWh_tol_discharge': float(c['dis'][1]), 'p_phys_excess_kWh_tol_charge': float(c['chg'][1])}


def _new_pphys_counters():
    """[so buoc, nang luong vuot kWh, muc vuot lon nhat kW] cho tung tang x chieu."""
    return {tag: {d: [0, 0.0, 0.0] for d in ('dis', 'chg')} for tag in ('raw', 'proj')}


def _pphys_metrics(c):
    out = {}
    for tag in ('raw', 'proj'):
        for d in ('dis', 'chg'):
            n, e, m = c[tag][d]
            out[f'p_phys_excess_steps_{tag}_{d}'] = float(n)
            out[f'p_phys_excess_kWh_{tag}_{d}'] = float(e)
            out[f'p_phys_excess_max_{tag}_{d}'] = float(m)
        out[f'p_phys_excess_steps_{tag}'] = float(c[tag]['dis'][0] + c[tag]['chg'][0])
        out[f'p_phys_excess_kWh_{tag}'] = float(c[tag]['dis'][1] + c[tag]['chg'][1])
    return out


def _proj_frac(a_raw, a_soc, tol=1e-9):
    """Ty le buoc bi CHIEU cat (|a_raw - a_soc| > tol). 0 o cac o khong chieu."""
    if not a_raw:
        return 0.0
    d = np.abs(np.asarray(a_raw) - np.asarray(a_soc))
    return float(np.count_nonzero(d > tol) / d.size)


def _proj_mean_abs(a_raw, a_soc):
    if not a_raw:
        return 0.0
    return float(np.mean(np.abs(np.asarray(a_raw) - np.asarray(a_soc))))


def _proj_max_abs(a_raw, a_soc):
    if not a_raw:
        return 0.0
    return float(np.max(np.abs(np.asarray(a_raw) - np.asarray(a_soc))))


def _material_setpoints(material):
    if material == 'water':
        return {'T_chiller': -5.0, 'T_return': 7.0, 'T_init': -5.0}
    if material == 'paraffin':
        return {'T_chiller': 18.0, 'T_return': 32.0, 'T_init': 18.0}
    raise ValueError(f"Unknown material: {material}")
