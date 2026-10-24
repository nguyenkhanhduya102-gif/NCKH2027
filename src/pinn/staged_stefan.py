import os
import numpy as np
import torch
import torch.nn as nn

from scipy.special import erf, erfc

from src.validate_stefan import stefan_lambda

DEVICE = 'cpu'
torch.set_default_dtype(torch.float32)

L_DOMAIN = 0.5
T_INIT = 0.5
T_WALL = -10.0
T_MELT = 0.0
T_END = 2000.0
RHO_S, RHO_L = 917.0, 1000.0
CP_S, CP_L = 2100.0, 4180.0
K_S, K_L = 2.2, 0.6
L_LAT = 334000.0


class Physics:

    def __init__(self, L=L_DOMAIN, T_init=T_INIT, T_wall=T_WALL, T_melt=T_MELT,
                 t_end=T_END, rho_s=RHO_S, rho_l=RHO_L, cp_s=CP_S, cp_l=CP_L,
                 k_s=K_S, k_l=K_L, L_lat=L_LAT):
        self.L, self.T_init, self.T_wall, self.T_melt = L, T_init, T_wall, T_melt
        self.t_end = t_end
        self.rho_s, self.rho_l = rho_s, rho_l
        self.cp_s, self.cp_l = cp_s, cp_l
        self.k_s, self.k_l = k_s, k_l
        self.L_lat = L_lat
        self.alpha_s = k_s / (rho_s * cp_s)
        self.alpha_l = k_l / (rho_l * cp_l)
        St = cp_s * (T_melt - T_wall) / L_lat
        self.St = St
        self.lam_one_phase = stefan_lambda(St, T_m=T_melt, T_w=T_wall,
                                           c_ps=cp_s, L=L_lat)
        self.lam = self._solve_lambda_two_phase()
        self.s_max = 2.0 * self.lam * np.sqrt(self.alpha_s * t_end)
        self.S_n = self.s_max / L
        self.T_scale = max(abs(T_wall - T_init), 1.0)

    def _solve_lambda_two_phase(self):
        from scipy.optimize import brentq

        r = np.sqrt(self.alpha_s / self.alpha_l)
        dT_s = self.T_melt - self.T_wall
        dT_l = self.T_init - self.T_melt
        if dT_s <= 0:
            return 0.0
        coef_l = (self.k_l / self.k_s) * r * dT_l / dT_s
        rhs_c = self.L_lat * np.sqrt(np.pi) / (self.cp_s * dT_s)

        def f(lam):
            return (np.exp(-lam ** 2) / erf(lam)
                    - coef_l * np.exp(-(lam * r) ** 2) / erfc(lam * r)
                    - lam * rhs_c)

        try:
            return brentq(f, 1e-8, 5.0)
        except ValueError:
            return self.lam_one_phase

    def front(self, t):
        return 2.0 * self.lam * np.sqrt(self.alpha_s * np.asarray(t, dtype=float))

    @property
    def S_stefan(self):
        T_sxi0 = (2.0 * self.lam * abs(self.T_melt - self.T_wall) * np.exp(-self.lam ** 2)
                  / (np.sqrt(np.pi) * erf(self.lam)))
        return self.rho_s * self.L_lat * self.L ** 2 * self.S_n ** 2 + 2.0 * self.t_end * self.k_s * T_sxi0

    def T_neumann(self, x, t):
        t = np.asarray(t, dtype=float)
        s = self.front(t)
        y = self.L - np.asarray(x, dtype=float)
        r = np.sqrt(self.alpha_s / self.alpha_l)

        ts = self.T_wall + (self.T_melt - self.T_wall) * \
            erf(y / (2.0 * np.sqrt(self.alpha_s * t))) / erf(self.lam)
        tl = self.T_init + (self.T_melt - self.T_init) * \
            erfc(y / (2.0 * np.sqrt(self.alpha_l * t))) / erfc(self.lam * r)
        return np.where(y <= s, ts, tl)


class MLP(nn.Module):
    def __init__(self, dims=(2, 64, 64, 64, 1), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FrontNet(nn.Module):

    def __init__(self, hidden=(32, 32), seed=0, S_n=1.0):
        super().__init__()
        torch.manual_seed(seed)
        dims = [1] + list(hidden) + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear) and m.out_features == 1:
                m.weight.data.mul_(0.01)
                m.bias.data.fill_(0.0)
        self.S_n = S_n

    def forward(self, tau):
        delta = self.net(tau)
        return self.S_n * tau * (1.0 + delta)


def _tridiag(a, d, c, b):
    n = len(d)
    dd, cc, bb = d.copy().astype(float), c.copy().astype(float), b.copy().astype(float)
    aa = a.copy().astype(float)
    for i in range(1, n):
        w = aa[i - 1] / dd[i - 1]
        dd[i] -= w * cc[i - 1]
        bb[i] -= w * bb[i - 1]
    out = np.empty(n)
    out[-1] = bb[-1] / dd[-1]
    for i in range(n - 2, -1, -1):
        out[i] = (bb[i] - cc[i] * out[i + 1]) / dd[i]
    return out


def fdm_heat1d(p, n_nodes=400, dt=0.5, T_wall=None):
    T_wall = p.T_wall if T_wall is None else T_wall
    alpha = p.alpha_l
    dx = p.L / n_nodes
    x = (np.arange(n_nodes) + 0.5) * dx
    T = np.full(n_nodes, p.T_init)
    r = alpha * dt / dx ** 2
    d = np.full(n_nodes, 1.0 + 2.0 * r)
    a = np.full(n_nodes - 1, -r)
    c = np.full(n_nodes - 1, -r)
    d[0] = 1.0 + r
    times, snap = [0.0], [T.copy()]
    for k in range(int(p.t_end / dt)):
        b = T.copy()
        b[-1] = T[-1] + r * T_wall
        T = _tridiag(a, d, c, b)
        if (k + 1) % 50 == 0:
            times.append((k + 1) * dt)
            snap.append(T.copy())
    return np.array(x), np.array(times), snap


def fdm_heat_2region(p, s0, n_nodes=400, dt=0.5):
    dx = p.L / n_nodes
    a0 = p.L - s0
    n_s = int(round(s0 / dx)); n_l = int(round(a0 / dx))
    xs_s = (np.arange(n_s) + 0.5) * dx + a0
    xs_l = (np.arange(n_l) + 0.5) * dx
    r_s, r_l = p.alpha_s * dt / dx ** 2, p.alpha_l * dt / dx ** 2
    T_s = np.full(n_s, p.T_init)
    T_l = np.full(n_l, p.T_init)
    d_s = np.full(n_s, 1 + 2 * r_s); a_s = np.full(n_s - 1, -r_s); c_s = np.full(n_s - 1, -r_s)
    d_l = np.full(n_l, 1 + 2 * r_l); a_l = np.full(n_l - 1, -r_l); c_l = np.full(n_l - 1, -r_l)
    d_l[0] = 1 + r_l
    snap, times = [], []
    for k in range(int(p.t_end / dt) + 1):
        if k % 50 == 0:
            snap.append((T_l.copy(), T_s.copy()))
            times.append(k * dt)
        b_s = T_s.copy()
        b_s[0] = T_s[0] + r_s * p.T_melt
        b_s[-1] = T_s[-1] + r_s * p.T_wall
        T_s = _tridiag(a_s, d_s, c_s, b_s)
        b_l = T_l.copy()
        b_l[-1] = T_l[-1] + r_l * p.T_melt
        T_l = _tridiag(a_l, d_l, c_l, b_l)
    return np.array(times), snap, xs_l, xs_s


def _leaf(*tensors):
    return tuple(t.detach().requires_grad_(True) for t in tensors)


def _scaled_solid_pde(model, p, xi_s, tau, s_n, ds_n):
    ones = torch.ones_like(xi_s)
    T = model(torch.cat([xi_s, tau], dim=1))
    T_tau = torch.autograd.grad(T, tau, grad_outputs=ones, create_graph=True)[0]
    T_xi = torch.autograd.grad(T, xi_s, grad_outputs=ones, create_graph=True)[0]
    T_xixi = torch.autograd.grad(T_xi, xi_s, grad_outputs=ones, create_graph=True)[0]
    c = 2.0 * p.t_end * tau * p.alpha_s / (p.L ** 2)
    return s_n ** 2 * T_tau + s_n * ds_n * (1.0 - xi_s) * T_xi - c * T_xixi, T


def _scaled_liquid_pde(model, p, xi_l, tau, s_n, ds_n):
    ones = torch.ones_like(xi_l)
    T = model(torch.cat([xi_l, tau], dim=1))
    T_tau = torch.autograd.grad(T, tau, grad_outputs=ones, create_graph=True)[0]
    T_xi = torch.autograd.grad(T, xi_l, grad_outputs=ones, create_graph=True)[0]
    T_xixi = torch.autograd.grad(T_xi, xi_l, grad_outputs=ones, create_graph=True)[0]
    c = 2.0 * p.t_end * tau * p.alpha_l / (p.L ** 2)
    return (1.0 - s_n) ** 2 * T_tau + (1.0 - s_n) * ds_n * xi_l * T_xi - c * T_xixi, T


def _stefan_residual(p, xi_s, tau, T_s, T_l, s_n, ds_n, xi_l):
    T_s_xi0 = torch.autograd.grad(
        T_s, xi_s, grad_outputs=torch.ones_like(xi_s), create_graph=True)[0]
    T_l_xi1 = torch.autograd.grad(
        T_l, xi_l, grad_outputs=torch.ones_like(xi_l), create_graph=True)[0]
    term = (p.rho_s * p.L_lat * p.L ** 2 * ds_n * s_n * (1.0 - s_n)
            - 2.0 * p.t_end * tau * p.k_l * s_n * T_l_xi1
            + 2.0 * p.t_end * tau * p.k_s * (1.0 - s_n) * T_s_xi0)
    return term


class LossBank:

    def __init__(self, keys, decay=0.95, w=1.0, normalize=False, freeze_after=0):
        self.keys = keys
        self.ema = {k: None for k in keys}
        self.decay = decay
        self.w = {k: (w if isinstance(w, (int, float)) else w.get(k, 1.0)) for k in keys}
        self.normalize = normalize
        self.freeze_after = freeze_after
        self.count = 0

    def add(self, comps):
        self.count += 1
        if self.freeze_after and self.count > self.freeze_after:
            return
        for k in self.keys:
            v = comps[k].detach()
            self.ema[k] = v if self.ema[k] is None else self.decay * self.ema[k] + (1 - self.decay) * v

    def total(self, comps, w_override=None):
        total = torch.zeros((), device=comps[self.keys[0]].device)
        for k in self.keys:
            c = comps[k]
            if self.normalize and self.ema[k] is not None:
                c = c / (self.ema[k] + 1e-9)
            w = (w_override.get(k, 1.0) if w_override else self.w[k])
            total = total + w * c
        return total


def train_0a(p, n_coll=800, n_iters=4000, lr=1e-3, hidden=(64, 64, 64),
             seed=0, verbose=True, tau_min=1e-3):
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    model = MLP(dims=[2] + list(hidden) + [1], seed=seed)
    c0 = 2.0 * p.t_end * p.alpha_l / (p.L ** 2)
    bank = LossBank(['pde', 'ic', 'bc_r', 'bc_l'], normalize=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.02)

    def loss_fn(xi, ti, xr, tr, xl, tl, xic, tic):
        xi, ti, xr, tr, xl, tl, xic, tic = _leaf(xi, ti, xr, tr, xl, tl, xic, tic)
        ones = torch.ones_like(xi)
        T = model(torch.cat([xi, ti], dim=1))
        T_tau = torch.autograd.grad(T, ti, grad_outputs=ones, create_graph=True)[0]
        T_xi = torch.autograd.grad(T, xi, grad_outputs=ones, create_graph=True)[0]
        T_xixi = torch.autograd.grad(T_xi, xi, grad_outputs=ones, create_graph=True)[0]
        r = T_tau - c0 * ti * T_xixi
        lp = torch.mean(r ** 2)
        T_r = model(torch.cat([xr, tr], dim=1))
        lbc_r = torch.mean(((T_r - p.T_wall) / p.T_scale) ** 2)
        T_l = model(torch.cat([xl, tl], dim=1))
        dTl = torch.autograd.grad(T_l, xl, grad_outputs=torch.ones_like(xl), create_graph=True)[0]
        lbc_l = torch.mean(((dTl / p.T_scale) ** 2))
        T_ic = model(torch.cat([xic, tic], dim=1))
        lic = torch.mean(((T_ic - p.T_init) / p.T_scale) ** 2)
        return {'pde': lp, 'ic': lic, 'bc_r': lbc_r, 'bc_l': lbc_l}

    def sample(seed_):
        g = torch.Generator().manual_seed(seed_)
        n = n_coll
        n_half = n // 2
        xi_uni = torch.rand(n - n_half, 1, generator=g)
        xi_bias = 1.0 - torch.rand(n_half, 1, generator=g) ** 2.5
        xi = torch.cat([xi_uni, xi_bias], dim=0)
        ti = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        n_b = max(64, n // 8)
        xr, tr = torch.ones(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xl, tl = torch.zeros(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xic = torch.rand(n_b, 1, generator=g)
        tic = torch.full((n_b, 1), tau_min)
        return xi, ti, xr, tr, xl, tl, xic, tic

    hist = {k: [] for k in bank.keys}
    for it in range(1, n_iters + 1):
        opt.zero_grad()
        comps = loss_fn(*sample(int(rs.randint(0, 1000000))))
        loss = bank.total(comps)
        loss.backward()
        opt.step()
        sched.step()
        bank.add(comps)
        if verbose and it % max(1, n_iters // 10) == 0:
            s = ' | '.join(f'{k} {comps[k].item():.2e}' for k in bank.keys)
            print(f'  0A it {it:5d} | loss {loss.item():.2e} | {s}')
        if it % 25 == 0:
            for k in bank.keys:
                hist[k].append(float(comps[k].item()))
    return {'T': model}, hist


def train_0b(p, s0, n_coll=800, n_iters=4000, lr=1e-3, hidden=(64, 64, 64),
             seed=0, verbose=True, tau_min=1e-3):
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    a0 = p.L - s0
    net_s = MLP(dims=[2] + list(hidden) + [1], seed=seed)
    net_l = MLP(dims=[2] + list(hidden) + [1], seed=seed + 1)
    c_s = 2.0 * p.t_end * p.alpha_s / (s0 ** 2)
    c_l = 2.0 * p.t_end * p.alpha_l / (a0 ** 2)
    bank = LossBank(['pde_s', 'pde_l', 'ic_s', 'ic_l', 'bc_r', 'bc_l', 'int'], normalize=False)
    params = list(net_s.parameters()) + list(net_l.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.02)

    def loss_fn(xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl, xiint, tint):
        xis, tis = _leaf(xis, tis); xil, til = _leaf(xil, til)
        xr, tr = _leaf(xr, tr); xl, tl = _leaf(xl, tl)
        xics, tics = _leaf(xics, tics); xicl, ticl = _leaf(xicl, ticl)
        xiint, tint = _leaf(xiint, tint)

        def pde(net, x, t, c):
            ones = torch.ones_like(x)
            T = net(torch.cat([x, t], dim=1))
            T_t = torch.autograd.grad(T, t, grad_outputs=ones, create_graph=True)[0]
            T_x = torch.autograd.grad(T, x, grad_outputs=ones, create_graph=True)[0]
            T_xx = torch.autograd.grad(T_x, x, grad_outputs=ones, create_graph=True)[0]
            return torch.mean((T_t - c * t * T_xx) ** 2), T

        lp_s, Ts = pde(net_s, xis, tis, c_s)
        lp_l, Tl = pde(net_l, xil, til, c_l)
        T_r = net_s(torch.cat([torch.ones_like(tr), tr], dim=1))
        lbc_r = torch.mean(((T_r - p.T_wall) / p.T_scale) ** 2)
        T_lx = net_l(torch.cat([xl, tl], dim=1))
        dT_lx = torch.autograd.grad(T_lx, xl, grad_outputs=torch.ones_like(xl), create_graph=True)[0]
        lbc_l = torch.mean(((dT_lx / p.T_scale) ** 2))
        T_ics = net_s(torch.cat([xics, tics], dim=1))
        lic_s = torch.mean(((T_ics - p.T_init) / p.T_scale) ** 2)
        T_icl = net_l(torch.cat([xicl, ticl], dim=1))
        lic_l = torch.mean(((T_icl - p.T_init) / p.T_scale) ** 2)
        T_si = net_s(torch.cat([torch.zeros_like(tint), tint], dim=1))
        T_li = net_l(torch.cat([torch.ones_like(tint), tint], dim=1))
        lint = torch.mean(((T_si - p.T_melt) / p.T_scale) ** 2 + ((T_li - p.T_melt) / p.T_scale) ** 2)
        return {'pde_s': lp_s, 'pde_l': lp_l, 'ic_s': lic_s, 'ic_l': lic_l,
                'bc_r': lbc_r, 'bc_l': lbc_l, 'int': lint}

    def sample(seed_):
        g = torch.Generator().manual_seed(seed_)
        n, n_b = n_coll, max(64, n_coll // 8)
        xis = torch.rand(n, 1, generator=g)
        tis = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xil = torch.rand(n, 1, generator=g)
        til = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xr, tr = torch.ones(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xl, tl = torch.zeros(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xics, tics = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), tau_min)
        xicl, ticl = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), tau_min)
        xiint, tint = torch.rand(n_b, 1, generator=g), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        return xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl, xiint, tint

    hist = {k: [] for k in bank.keys}
    for it in range(1, n_iters + 1):
        opt.zero_grad()
        comps = loss_fn(*sample(int(rs.randint(0, 1000000))))
        loss = bank.total(comps)
        loss.backward()
        opt.step()
        sched.step()
        bank.add(comps)
        if verbose and it % max(1, n_iters // 10) == 0:
            s = ' | '.join(f'{k} {comps[k].item():.2e}' for k in bank.keys)
            print(f'  0B it {it:5d} | loss {loss.item():.2e} | {s}')
        if it % 25 == 0:
            for k in bank.keys:
                hist[k].append(float(comps[k].item()))
    return {'Ts': net_s, 'Tl': net_l}, hist


def _tau_of_t(p, t):
    return np.sqrt(np.asarray(t, dtype=float) / p.t_end)


def train_0c(p, t_min=7.0, n_coll=800, n_iters=4000, lr=1e-3, hidden=(64, 64, 64),
             seed=0, verbose=True):
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    tau_min = _tau_of_t(p, t_min)
    net_s = MLP(dims=[2] + list(hidden) + [1], seed=seed)
    net_l = MLP(dims=[2] + list(hidden) + [1], seed=seed + 1)
    bank = LossBank(['pde_s', 'pde_l', 'ic_s', 'ic_l', 'bc_r', 'bc_l', 'int'], normalize=False)
    opt = torch.optim.Adam(list(net_s.parameters()) + list(net_l.parameters()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.02)

    def s_n(tau):
        return p.S_n * tau

    def loss_fn(xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl, xiint, tint):
        xis, tis = _leaf(xis, tis); xil, til = _leaf(xil, til)
        xr, tr = _leaf(xr, tr); xl, tl = _leaf(xl, tl)
        xics, tics = _leaf(xics, tics); xicl, ticl = _leaf(xicl, ticl)
        xiint, tint = _leaf(xiint, tint)
        sn_s, dsn_s = s_n(tis), p.S_n * torch.ones_like(tis)
        rp_s, Ts = _scaled_solid_pde(net_s, p, xis, tis, sn_s, dsn_s)
        lp_s = torch.mean(rp_s ** 2)
        sn_l, dsn_l = s_n(til), p.S_n * torch.ones_like(til)
        rp_l, Tl = _scaled_liquid_pde(net_l, p, xil, til, sn_l, dsn_l)
        lp_l = torch.mean(rp_l ** 2)
        T_r = net_s(torch.cat([torch.ones_like(tr), tr], dim=1))
        lbc_r = torch.mean(((T_r - p.T_wall) / p.T_scale) ** 2)
        T_lx = net_l(torch.cat([xl, tl], dim=1))
        dT_lx = torch.autograd.grad(T_lx, xl, grad_outputs=torch.ones_like(xl), create_graph=True)[0]
        lbc_l = torch.mean(((dT_lx / p.T_scale) / p.T_scale) ** 2)
        T_ics = net_s(torch.cat([xics, tics], dim=1))
        T_ref_s = _neumann_solid(p, xics, tics, t_min, tau_min)
        lic_s = torch.mean(((T_ics - T_ref_s) / p.T_scale) ** 2)
        T_icl = net_l(torch.cat([xicl, ticl], dim=1))
        lic_l = torch.mean(((T_icl - p.T_init) / p.T_scale) ** 2)
        T_si = net_s(torch.cat([torch.zeros_like(tint), tint], dim=1))
        T_li = net_l(torch.cat([torch.ones_like(tint), tint], dim=1))
        lint = torch.mean(((T_si - p.T_melt) / p.T_scale) ** 2 + ((T_li - p.T_melt) / p.T_scale) ** 2)
        return {'pde_s': lp_s, 'pde_l': lp_l, 'ic_s': lic_s, 'ic_l': lic_l,
                'bc_r': lbc_r, 'bc_l': lbc_l, 'int': lint}

    def sample(seed_):
        g = torch.Generator().manual_seed(seed_)
        n, n_b = n_coll, max(64, n_coll // 8)
        xis = torch.rand(n, 1, generator=g)
        tis = (torch.rand(n, 1, generator=g) ** 1.3) * (1 - tau_min) + tau_min
        xil = torch.rand(n, 1, generator=g)
        til = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xr, tr = torch.ones(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * (1 - tau_min) + tau_min
        xl, tl = torch.zeros(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xics, tics = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), tau_min)
        xicl, ticl = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), 1e-4)
        xiint, tint = torch.rand(n_b, 1, generator=g), torch.rand(n_b, 1, generator=g) ** 1.3 * (1 - tau_min) + tau_min
        return xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl, xiint, tint

    hist = {k: [] for k in bank.keys}
    for it in range(1, n_iters + 1):
        opt.zero_grad()
        comps = loss_fn(*sample(int(rs.randint(0, 1000000))))
        loss = bank.total(comps)
        loss.backward()
        opt.step()
        sched.step()
        bank.add(comps)
        if verbose and it % max(1, n_iters // 10) == 0:
            s = ' | '.join(f'{k} {comps[k].item():.2e}' for k in bank.keys)
            print(f'  0C it {it:5d} | loss {loss.item():.2e} | {s}')
        if it % 25 == 0:
            for k in bank.keys:
                hist[k].append(float(comps[k].item()))
    return {'Ts': net_s, 'Tl': net_l, 'front': s_n}, hist


def _neumann_solid(p, xi_s, tau, t_min, tau_min):
    t = p.t_end * tau.detach() ** 2
    t_np = t.numpy()
    s_t = p.front(t_np).reshape(-1, 1)
    y = s_t * (1.0 - xi_s.detach().numpy())
    denom = (2.0 * np.sqrt(p.alpha_s * t_np)).reshape(-1, 1)
    ts = p.T_wall + (p.T_melt - p.T_wall) * erf(y / (denom + 1e-30)) / erf(p.lam)
    return torch.from_numpy(ts.astype(np.float32))


def train_0d(p, t_min=7.0, n_coll=800, n_iters=4000, lr=1e-3, hidden=(64, 64, 64),
             front_hidden=(32, 32), w_stefan=1.0, n_warmup=0, seed=0, verbose=True):
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    tau_min = _tau_of_t(p, t_min)
    net_s = MLP(dims=[2] + list(hidden) + [1], seed=seed)
    net_l = MLP(dims=[2] + list(hidden) + [1], seed=seed + 1)
    front = FrontNet(hidden=front_hidden, seed=seed + 2, S_n=p.S_n)
    temp_keys = ['pde_s', 'pde_l', 'ic_s', 'ic_l', 'bc_r', 'bc_l', 'int']
    bank = LossBank(temp_keys + ['stefan', 's_ic'], normalize=False)
    s_stefan2 = float(p.S_stefan) ** 2
    opt_all = torch.optim.Adam(list(net_s.parameters()) + list(net_l.parameters())
                               + list(front.parameters()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_all, T_max=n_iters, eta_min=lr * 0.02)

    def loss_fn(batch, phase):
        (xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl,
         xiint, tint, tisf) = batch
        xis, tis = _leaf(xis, tis); xil, til = _leaf(xil, til)
        xr, tr = _leaf(xr, tr); xl, tl = _leaf(xl, tl)
        xics, tics = _leaf(xics, tics); xicl, ticl = _leaf(xicl, ticl)
        xiint, tint = _leaf(xiint, tint)
        tisf = tisf.detach().requires_grad_(True)

        if phase == 'warmup':
            sn_s, dsn_s = p.S_n * tis, p.S_n * torch.ones_like(tis)
            sn_l, dsn_l = p.S_n * til, p.S_n * torch.ones_like(til)
            comps = _temp_losses(p, net_s, net_l, xis, tis, xil, til,
                                 xr, tr, xl, tl, xics, tics, xicl, ticl,
                                 xiint, tint, sn_s, dsn_s, sn_l, dsn_l,
                                 t_min, tau_min)
            comps['stefan'] = torch.zeros((), dtype=torch.float32)
            comps['s_ic'] = torch.zeros((), dtype=torch.float32)
            return comps, sum(comps[k] for k in temp_keys)

        sn_s = front(tis)
        dsn_s = torch.autograd.grad(sn_s, tis, grad_outputs=torch.ones_like(tis),
                                    create_graph=True)[0]
        sn_l = front(til)
        dsn_l = torch.autograd.grad(sn_l, til, grad_outputs=torch.ones_like(til),
                                    create_graph=True)[0]
        comps = _temp_losses(p, net_s, net_l, xis, tis, xil, til,
                             xr, tr, xl, tl, xics, tics, xicl, ticl,
                             xiint, tint, sn_s, dsn_s, sn_l, dsn_l,
                             t_min, tau_min)

        xi_s0 = torch.zeros_like(tisf, requires_grad=True)
        xi_l1 = torch.ones_like(tisf, requires_grad=True)
        T_sf = net_s(torch.cat([xi_s0, tisf], dim=1))
        T_lf = net_l(torch.cat([xi_l1, tisf], dim=1))
        s_f = front(tisf)
        ds_f = torch.autograd.grad(s_f, tisf, grad_outputs=torch.ones_like(tisf),
                                   create_graph=True)[0]
        r_stef = _stefan_residual(p, xi_s0, tisf, T_sf, T_lf, s_f, ds_f, xi_l1)
        comps['stefan'] = torch.mean(r_stef ** 2)
        tau_min_t = torch.tensor([[float(tau_min)]], dtype=torch.float32)
        comps['s_ic'] = torch.mean((front(tau_min_t) - p.S_n * tau_min) ** 2)
        loss = (sum(comps[k] for k in temp_keys)
                + w_stefan * comps['stefan'] / s_stefan2
                + 10.0 * comps['s_ic'])
        return comps, loss

    def sample(seed_):
        g = torch.Generator().manual_seed(seed_)
        n, n_b = n_coll, max(64, n_coll // 8)
        xis = torch.rand(n, 1, generator=g)
        tis = (torch.rand(n, 1, generator=g) ** 1.3) * (1 - tau_min) + tau_min
        xil = torch.rand(n, 1, generator=g)
        til = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xr, tr = torch.ones(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * (1 - tau_min) + tau_min
        xl, tl = torch.zeros(n_b, 1), torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xics, tics = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), tau_min)
        xicl, ticl = torch.rand(n_b, 1, generator=g), torch.full((n_b, 1), 1e-4)
        xiint, tint = torch.rand(n_b, 1, generator=g), torch.rand(n_b, 1, generator=g) ** 1.3 * (1 - tau_min) + tau_min
        tisf = torch.rand(n_b, 1, generator=g) ** 1.3 * (1 - tau_min) + tau_min
        return (xis, tis, xil, til, xr, tr, xl, tl, xics, tics, xicl, ticl, xiint, tint, tisf)

    hist = {k: [] for k in bank.keys}
    total_iters = n_warmup + n_iters
    for it in range(1, total_iters + 1):
        opt_all.zero_grad()
        phase = 'warmup' if it <= n_warmup else 'full'
        batch = sample(int(rs.randint(0, 1000000)))
        comps, loss = loss_fn(batch, phase)
        loss.backward()
        opt_all.step()
        sched.step()
        bank.add(comps)
        if verbose and it % max(1, total_iters // 10) == 0:
            s = ' | '.join(f'{k} {comps[k].item():.2e}' for k in bank.keys)
            print(f'  0D[{phase[0]}] it {it:5d}/{total_iters} | loss {loss.item():.2e} | {s}')
        if it % 25 == 0:
            for k in bank.keys:
                hist[k].append(float(comps[k].item()))
    return {'Ts': net_s, 'Tl': net_l, 'front': front}, hist


def _temp_losses(p, net_s, net_l, xis, tis, xil, til, xr, tr, xl, tl,
                 xics, tics, xicl, ticl, xiint, tint,
                 sn_s, dsn_s, sn_l, dsn_l, t_min, tau_min):
    rp_s, Ts = _scaled_solid_pde(net_s, p, xis, tis, sn_s, dsn_s)
    lp_s = torch.mean(rp_s ** 2)
    rp_l, Tl = _scaled_liquid_pde(net_l, p, xil, til, sn_l, dsn_l)
    lp_l = torch.mean(rp_l ** 2)

    T_r = net_s(torch.cat([torch.ones_like(tr), tr], dim=1))
    lbc_r = torch.mean(((T_r - p.T_wall) / p.T_scale) ** 2)
    T_lx = net_l(torch.cat([xl, tl], dim=1))
    dT_lx = torch.autograd.grad(T_lx, xl, grad_outputs=torch.ones_like(xl), create_graph=True)[0]
    lbc_l = torch.mean(((dT_lx / p.T_scale) ** 2))

    T_ics = net_s(torch.cat([xics, tics], dim=1))
    T_ref_s = _neumann_solid(p, xics, tics, t_min, tau_min)
    lic_s = torch.mean(((T_ics - T_ref_s) / p.T_scale) ** 2)
    T_icl = net_l(torch.cat([xicl, ticl], dim=1))
    lic_l = torch.mean(((T_icl - p.T_init) / p.T_scale) ** 2)

    T_si = net_s(torch.cat([torch.zeros_like(tint), tint], dim=1))
    T_li = net_l(torch.cat([torch.ones_like(tint), tint], dim=1))
    lint = torch.mean(((T_si - p.T_melt) / p.T_scale) ** 2 + ((T_li - p.T_melt) / p.T_scale) ** 2)
    return {'pde_s': lp_s, 'pde_l': lp_l, 'ic_s': lic_s, 'ic_l': lic_l,
            'bc_r': lbc_r, 'bc_l': lbc_l, 'int': lint}


def eval_field_0c_0d(p, nets, x_n_grid, tau_grid, use_learned_s=True):
    Ts, Tl = nets['Ts'], nets['Tl']
    front = nets['front']
    T_out = np.zeros((len(tau_grid), len(x_n_grid)))
    s_n_list = []
    with torch.no_grad():
        for i, tau in enumerate(tau_grid):
            tau_t = torch.full((1, 1), float(tau), dtype=torch.float32)
            if callable(front) and not isinstance(front, (int, float)):
                s_n = float(front(tau_t).item())
            else:
                s_n = p.S_n * tau
            s_n_list.append(s_n)
            for j, xn in enumerate(x_n_grid):
                if xn >= 1 - s_n:
                    xi = torch.tensor([[min((xn - (1 - s_n)) / s_n, 1.0)]], dtype=torch.float32)
                    T_out[i, j] = Ts(torch.cat([xi, tau_t], dim=1)).item()
                else:
                    xi = torch.tensor([[xn / (1 - s_n)]], dtype=torch.float32)
                    T_out[i, j] = Tl(torch.cat([xi, tau_t], dim=1)).item()
    return T_out, np.array(s_n_list)


def eval_field_0a(p, net, x_n_grid, tau_grid):
    T_out = np.zeros((len(tau_grid), len(x_n_grid)))
    with torch.no_grad():
        for i, tau in enumerate(tau_grid):
            tau_t = torch.full((1, 1), float(tau), dtype=torch.float32)
            for j, xn in enumerate(x_n_grid):
                x_t = torch.tensor([[xn]], dtype=torch.float32)
                T_out[i, j] = net(torch.cat([x_t, tau_t], dim=1)).item()
    return T_out


def eval_field_0b(p, nets, x_n_grid, tau_grid, s0):
    Ts, Tl = nets['Ts'], nets['Tl']
    a0 = p.L - s0
    T_out = np.zeros((len(tau_grid), len(x_n_grid)))
    with torch.no_grad():
        for i, tau in enumerate(tau_grid):
            tau_t = torch.full((1, 1), float(tau), dtype=torch.float32)
            for j, xn in enumerate(x_n_grid):
                if xn * p.L >= a0:
                    xi = torch.tensor([[(xn * p.L - a0) / s0]], dtype=torch.float32)
                    T_out[i, j] = Ts(torch.cat([xi, tau_t], dim=1)).item()
                else:
                    xi = torch.tensor([[xn * p.L / a0]], dtype=torch.float32)
                    T_out[i, j] = Tl(torch.cat([xi, tau_t], dim=1)).item()
    return T_out


def rmse_vs(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def final_loss_values(bank):
    return {k: float(bank.ema[k]) for k in bank.keys}


def make_physics():
    return Physics()
