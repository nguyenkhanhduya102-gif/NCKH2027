import torch
import torch.nn as nn
import numpy as np

DEVICE = 'cpu'
torch.set_default_dtype(torch.float32)


class EnthalpyParams:

    def __init__(self, material='water', center='freeze'):
        self.material = material
        if material == 'water':
            self.rho_s, self.rho_l = 917.0, 1000.0
            self.cp_s, self.cp_l = 2100.0, 4180.0
            self.k_s, self.k_l = 2.2, 0.6
            self.L = 334000.0
            self.T_melt, self.T_freeze, self.T_range = 0.0, -0.5, 0.5
        elif material in ('paraffin', 'paraffin_rt25'):
            self.rho_s, self.rho_l = 860.0, 780.0
            self.cp_s, self.cp_l = 2000.0, 2200.0
            self.k_s, self.k_l = 0.24, 0.45
            self.L = 180000.0
            self.T_melt, self.T_freeze, self.T_range = 25.0, 23.0, 2.0
        else:
            raise ValueError(f"Unknown material: {material}")

        if center == 'freeze':
            self.Tc = self.T_freeze
        elif center == 'melt':
            self.Tc = self.T_melt
        elif center == 'mid':
            self.Tc = 0.5 * (self.T_melt + self.T_freeze)
        else:
            raise ValueError(f"Unknown center: {center}")

        dT = self.T_range
        self.H_s = self.rho_s * self.cp_s * (self.Tc - dT)
        self.H_l = (self.rho_s * self.cp_s * self.Tc + self.rho_l * self.L
                    + self.rho_l * self.cp_l * (self.Tc + dT))
        self.H_scale = max(self.H_l, 1.0)

    def H_to_T(self, H):
        frac = (H - self.H_s) / (self.H_l - self.H_s)
        f = torch.clamp(frac, 0.0, 1.0)
        T_mushy = (self.Tc - self.T_range) + f * (2 * self.T_range)
        T_solid = H / (self.rho_s * self.cp_s)
        T_liquid = (H - self.rho_s * self.cp_s * self.Tc - self.rho_l * self.L) \
            / (self.rho_l * self.cp_l)
        return torch.where(H <= self.H_s, T_solid,
               torch.where(H >= self.H_l, T_liquid, T_mushy))

    def liquid_fraction(self, H):
        frac = (H - self.H_s) / (self.H_l - self.H_s)
        return torch.clamp(frac, 0.0, 1.0)

    def conductivity(self, f):
        return self.k_s + f * (self.k_l - self.k_s)

    def T_to_H(self, T):
        T = np.asarray(T, dtype=float)
        Tc, dT = self.Tc, self.T_range
        H_s, H_l = self.H_s, self.H_l
        f = np.clip((T - (Tc - dT)) / (2 * dT), 0.0, 1.0)
        H_solid = self.rho_s * self.cp_s * T
        H_liquid = self.rho_l * self.cp_l * T + self.rho_s * self.cp_s * Tc + self.rho_l * self.L
        H_mushy = H_s + f * (H_l - H_s)
        return np.where(T < Tc - dT, H_solid, np.where(T > Tc + dT, H_liquid, H_mushy))


def make_params(material='water', center='freeze'):
    return EnthalpyParams(material=material, center=center)


H_to_T = EnthalpyParams.H_to_T
liquid_fraction = EnthalpyParams.liquid_fraction
conductivity = EnthalpyParams.conductivity


class EnthalpyPINN(nn.Module):

    def __init__(self, hidden=(64, 64, 64), seed=0):
        super().__init__()
        torch.manual_seed(seed)
        np.random.seed(seed)
        dims = [2] + list(hidden) + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt)


def _time_chain_factor(ti, time_power):
    if time_power == 1.0:
        return torch.ones_like(ti)
    t_n = ti ** (1.0 / time_power)
    fac = time_power * t_n ** (time_power - 1.0)
    return torch.clamp(fac, max=200.0)


def pinn_loss(model, p, L, T_wall_C, c_coeff,
              xi, ti, xr, tr, xl, tl, xic, tic, H_ic_n, T_scale=1.0,
              time_power=1.0):
    ones = torch.ones_like(xi)

    H_n = model(torch.cat([xi, ti], dim=1))
    H = H_n * p.H_scale
    T = p.H_to_T(H)

    dHn_dtau = torch.autograd.grad(H_n, ti, grad_outputs=ones, create_graph=True)[0]
    dHn_dt = dHn_dtau * _time_chain_factor(ti, time_power)
    dT_dx = torch.autograd.grad(T, xi, grad_outputs=ones, create_graph=True)[0]
    f = p.liquid_fraction(H)
    k = p.conductivity(f)
    flux = k * dT_dx
    dflux_dx = torch.autograd.grad(flux, xi, grad_outputs=ones, create_graph=True)[0]
    r_pde = dHn_dt - c_coeff * dflux_dx
    loss_pde = torch.mean(r_pde ** 2)

    H_r = model(torch.cat([xr, tr], dim=1))
    T_r = p.H_to_T(H_r * p.H_scale)
    loss_bc_r = torch.mean(((T_r - T_wall_C) / T_scale) ** 2)

    H_l = model(torch.cat([xl, tl], dim=1))
    T_l = p.H_to_T(H_l * p.H_scale)
    dT_l_dx = torch.autograd.grad(T_l, xl, grad_outputs=torch.ones_like(xl),
                                  create_graph=True)[0]
    loss_bc_l = torch.mean(((dT_l_dx * (L / p.H_scale)) / T_scale) ** 2)

    H_icp = model(torch.cat([xic, tic], dim=1))
    loss_ic = torch.mean((H_icp - H_ic_n) ** 2)

    return loss_pde, loss_bc_r, loss_bc_l, loss_ic


def train_stefan_pinn(p, L=0.5, T_init_C=0.5, T_wall_C=-10.0, t_end=2000.0,
                      n_coll=1500, n_iters=8000, lbfgs_iters=0,
                      data_points=None, data_weight=0.0, data_weights=None, lr=1e-3,
                      w_pde=1.0, w_bc=50.0, w_ic=50.0, hidden=(64, 64, 64),
                      seed=0, device='cpu', verbose=True, time_power=1.0):
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    model = EnthalpyPINN(hidden=hidden, seed=seed).to(device)

    H_ic = p.T_to_H(T_init_C)
    H_ic_n = float(H_ic / p.H_scale)
    c_coeff = t_end / (p.H_scale * L * L)
    T_scale = max(abs(T_wall_C - T_init_C), 1.0)

    def loss_fn(xi, ti, xr, tr, xl, tl, xic, tic):
        xi, ti = xi.detach().requires_grad_(True), ti.detach().requires_grad_(True)
        xr, tr = xr.detach().requires_grad_(True), tr.detach().requires_grad_(True)
        xl, tl = xl.detach().requires_grad_(True), tl.detach().requires_grad_(True)
        xic, tic = xic.detach().requires_grad_(True), tic.detach().requires_grad_(True)
        loss_pde, loss_bc_r, loss_bc_l, loss_ic = pinn_loss(
            model, p, L, T_wall_C, c_coeff,
            xi, ti, xr, tr, xl, tl, xic, tic, H_ic_n, T_scale=T_scale,
            time_power=time_power)
        loss = w_pde * loss_pde + w_bc * loss_bc_r + w_bc * loss_bc_l + w_ic * loss_ic
        if data_weight > 0 and data_points is not None:
            xs_n, ts_n, H_n = data_points
            xt = torch.from_numpy(np.stack(
                [np.asarray(xs_n, dtype=np.float32) / L,
                 (np.asarray(ts_n, dtype=np.float32) / t_end) ** time_power], axis=1)).float()
            H_pred_n = model(xt)[:, 0]
            H_data_n = torch.from_numpy(H_n).float()
            if data_weights is not None:
                w = torch.from_numpy(data_weights).float()
                loss_data = torch.sum(w * (H_pred_n - H_data_n) ** 2) / (w.sum() + 1e-9)
            else:
                loss_data = torch.mean((H_pred_n - H_data_n) ** 2)
            loss = loss + data_weight * loss_data
        else:
            loss_data = torch.tensor(0.0)
        return loss, loss_pde, loss_bc_r, loss_bc_l, loss_ic, loss_data

    def sample_batch(seed_, n=None):
        n = n or n_coll
        g = torch.Generator().manual_seed(seed_)
        n_b = max(64, n // 8)
        n_half = n // 2
        xi_uni = torch.rand(n - n_half, 1, generator=g)
        xi_bias = 1.0 - torch.rand(n_half, 1, generator=g) ** 2.5
        xi = torch.cat([xi_uni, xi_bias], dim=0)
        ti = torch.rand(n, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xr = torch.ones(n_b, 1)
        tr = torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xl = torch.zeros(n_b, 1)
        tl = torch.rand(n_b, 1, generator=g) ** 1.3 * 0.999 + 0.001
        xic = torch.rand(n_b, 1, generator=g)
        tic = torch.full((n_b, 1), 1e-4)
        return xi, ti, xr, tr, xl, tl, xic, tic

    losses = {'pde': [], 'bc_r': [], 'bc_l': [], 'ic': [], 'data': []}

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.02)
    for it in range(1, n_iters + 1):
        opt.zero_grad()
        loss, lp, lr_, ll, lic, ld = loss_fn(*sample_batch(int(rs.randint(0, 1000000))))
        loss.backward()
        opt.step()
        sched.step()
        if verbose and it % max(1, n_iters // 10) == 0:
            print(f"  Adam-1 iter {it:5d}/{n_iters} | loss {loss.item():.3e} | "
                  f"pde {lp.item():.3e} | bc_r {lr_.item():.3e} | ic {lic.item():.3e} | "
                  f"data {ld.item():.3e}")
        if it % 50 == 0:
            losses['pde'].append(float(lp.item()))
            losses['bc_r'].append(float(lr_.item()))
            losses['bc_l'].append(float(ll.item()))
            losses['ic'].append(float(lic.item()))

    n2 = int(n_iters * 0.5) if lbfgs_iters > 0 else 0
    if n2 > 0:
        opt2 = torch.optim.Adam(model.parameters(), lr=lr * 0.1)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=n2, eta_min=lr * 0.01)
        fix = sample_batch(seed + 7)
        for it in range(1, n2 + 1):
            opt2.zero_grad()
            loss, lp, lr_, ll, lic, ld = loss_fn(*fix)
            loss.backward()
            opt2.step()
            sched2.step()
            if verbose and it % max(1, n2 // 5) == 0:
                print(f"  Adam-2 iter {it:5d}/{n2} | loss {loss.item():.3e} | "
                      f"pde {lp.item():.3e} | bc_r {lr_.item():.3e} | ic {lic.item():.3e}")
            if it % 50 == 0:
                losses['pde'].append(float(lp.item()))
                losses['bc_r'].append(float(lr_.item()))

    return model, losses


def pinn_field(model, p, L, t_end, H_ic_n, xs_m, ts_m, time_power=1.0):
    model.eval()
    xs_m = np.atleast_1d(np.asarray(xs_m, dtype=np.float32))
    ts_m = np.atleast_1d(np.asarray(ts_m, dtype=np.float32))
    if ts_m.size == 1 and xs_m.size > 1:
        ts_m = np.full(xs_m.size, ts_m[0])
    elif xs_m.size == 1 and ts_m.size > 1:
        xs_m = np.full(ts_m.size, xs_m[0])
    with torch.no_grad():
        xs_n = torch.from_numpy(xs_m / L)
        ts_n = torch.from_numpy((ts_m / t_end) ** time_power)
        xt = torch.stack([xs_n, ts_n], dim=1)
        H_n = model(xt)[:, 0]
    return (H_n.numpy() * p.H_scale)


def pinn_front(model, p, L, t_end, H_ic_n, t, n_grid=400, time_power=1.0):
    xs = np.linspace(0, 1, n_grid)
    H = pinn_field(model, p, L, t_end, H_ic_n, xs * L, np.full(n_grid, t),
                   time_power=time_power)
    f = np.clip((H - p.H_s) / (p.H_l - p.H_s), 0, 1)
    if np.max(f) < 0.5 or np.min(f) > 0.5:
        return L
    x_front = float(np.interp(0.5, f[::-1], (xs * L)[::-1]))
    return L - x_front
