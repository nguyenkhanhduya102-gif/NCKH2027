import numpy as np


class ZoneThermalModel:

    """Mo hinh vung TUONG DUONG gop (aggregate equivalent 1R1C)."""

    def __init__(self, floor_area=11345.0, T_set=24.0, comfort_band=1.0,
                 mass_per_area=120e3, ua_per_area=0.96):
        self.floor_area = floor_area
        self.T_set = T_set
        self.comfort_band = comfort_band
        self.mass_per_area = mass_per_area
        self.ua_per_area = ua_per_area
        self.C_z = mass_per_area * floor_area
        self.UA_z = ua_per_area * floor_area
        self.T_zone = T_set

    def reset(self, T_zone=None):
        self.T_zone = self.T_set if T_zone is None else float(T_zone)
        return self.T_zone

    def step(self, Q_unmet_kW, dt):
        Q = max(0.0, float(Q_unmet_kW)) * 1000.0
        dT = (Q - self.UA_z * (self.T_zone - self.T_set)) * dt / self.C_z
        self.T_zone += dT
        return self.T_zone, self.comfort_excess()

    def comfort_excess(self):
        return max(0.0, abs(self.T_zone - self.T_set) - self.comfort_band)


class RewardModel:

    """Ham thuong theo De cuong 6.3: R = -(w_e e_hat + w_c c_hat + lam r_hat^2 + w_sw da_hat)."""

    def __init__(self, w_e=1.0, w_c=8.0, w_sw=0.05, w_ls=0.0,
                 w_int=0.0, w_unmet=0.0,
                 dT_max=3.0, cost_ref_day=None):
        self.w_e, self.w_c = w_e, w_c
        self.w_sw, self.w_ls = w_sw, w_ls
        self.w_int, self.w_unmet = w_int, w_unmet
        self.dT_max = dT_max
        self.cost_ref_day = cost_ref_day

    def set_reference(self, prices_day, loads_day, dt, steps_per_day):
        prices = np.asarray(prices_day, dtype=float)
        loads = np.asarray(loads_day, dtype=float)
        if len(prices) != len(loads):
            if len(prices) % len(loads) != 0:
                raise ValueError('Do phan giai gia phai la boi so cua do phan giai tai')
            loads = np.repeat(loads, len(prices) // len(loads))
        cost_day = float(np.sum(loads * prices) * dt / 3600.0)
        self.cost_ref_day = max(cost_day, 1.0)
        self.cost_ref_step = self.cost_ref_day / max(steps_per_day, 1)
        return self.cost_ref_day

    def terms(self, elec_cost, comfort_excess, grid_power, action, prev_action,
              residual_penalty=0.0, price_dev=0.0, soc=0.5, soc_value_delta=0.0,
              p_int_hat=0.0, p_unmet_hat=0.0):
        cost_ref_step = max(getattr(self, 'cost_ref_step', 1.0), 1e-9)
        e_hat = elec_cost / cost_ref_step
        soc_hat = -soc_value_delta / cost_ref_step
        c_hat = (comfort_excess / self.dT_max) ** 2
        int_hat = float(p_int_hat) ** 2
        unmet_hat = float(p_unmet_hat) ** 2
        da_hat = ((action - prev_action) / 2.0) ** 2

        ls_bonus = 0.0
        if self.w_ls > 0:
            if action < -0.01 and soc < 0.9:
                ls_bonus = abs(action) * max(0.0, price_dev)
            elif action > 0.01 and soc > 0.1:
                ls_bonus = abs(action) * max(0.0, -price_dev)

        terms = {
            'e': self.w_e * e_hat,
            'soc': self.w_e * soc_hat,
            'c': self.w_c * c_hat,
            'phys': residual_penalty,
            'sw': self.w_sw * da_hat,
            'ls': -self.w_ls * ls_bonus,
            'svc_int': self.w_int * int_hat,
            'svc_unmet': self.w_unmet * unmet_hat,
        }
        reward = -sum(terms.values())
        terms['raw'] = {'e_hat': e_hat, 'soc_hat': soc_hat, 'c_hat': c_hat,
                        'da_hat': da_hat, 'ls_bonus': ls_bonus,
                        'int_hat': int_hat, 'unmet_hat': unmet_hat}
        return reward, terms
