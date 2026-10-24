import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def collect_transitions(env_factory, n_episodes=20, policy=None, seed=0,
                        verbose=False):
    rng = np.random.RandomState(seed)
    H_in, Q_in, dH_out = [], [], []
    dt = None
    for ep in range(n_episodes):
        env = env_factory()
        obs, info = env.reset(seed=seed + ep)
        dt = env.dt
        done = False
        while not done:
            a = (rng.uniform(-1, 1) if policy is None
                 else float(policy(env, obs, info)))
            H_before = env.pcm.H.copy()
            obs, _r, term, trunc, info = env.step(np.array([a]))
            done = term or trunc
            q = env.last_Q_source
            q_arr = np.full(env.pcm.n_nodes, q) if np.isscalar(q) else np.asarray(q)
            H_in.append(H_before)
            Q_in.append(q_arr)
            dH_out.append(env.pcm.H - H_before)
        if verbose:
            print(f"  episode {ep + 1}/{n_episodes}: {len(H_in)} mau")
    return {'H_in': np.array(H_in), 'Q_in': np.array(Q_in),
            'dH': np.array(dH_out), 'dt': dt}


if _HAS_TORCH:

    class _MLPNet(nn.Module):

        def __init__(self, n_nodes, hidden=(128, 128), seed=0):
            super().__init__()
            torch.manual_seed(seed)
            dims = [2 * n_nodes] + list(hidden) + [n_nodes]
            layers = []
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    layers.append(nn.Tanh())
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    class _LSTMNet(nn.Module):

        def __init__(self, n_nodes, hidden=64, layers=2, seed=0):
            super().__init__()
            torch.manual_seed(seed)
            self.n_nodes = n_nodes
            self.lstm = nn.LSTM(input_size=2, hidden_size=hidden,
                                num_layers=layers, batch_first=True,
                                bidirectional=True)
            self.head = nn.Linear(2 * hidden, 1)

        def forward(self, x):
            b = x.shape[0]
            seq = x.view(b, 2, self.n_nodes).transpose(1, 2)
            out, _ = self.lstm(seq)
            return self.head(out).squeeze(-1)


class DataDrivenSurrogate:

    def __init__(self, twin, kind='lstm', hidden=None, seed=0, device='cpu'):
        if not _HAS_TORCH:
            raise ImportError("Can pytorch de dung DataDrivenSurrogate.")
        self.name = f'{kind}_surrogate'
        self.kind = kind
        self.twin = twin
        self.n = twin.n_nodes
        self.device = device
        self.seed = seed

        if kind == 'lstm':
            self.net = _LSTMNet(self.n, hidden=hidden or 64, seed=seed).to(device)
        elif kind == 'mlp':
            self.net = _MLPNet(self.n, hidden=hidden or (128, 128), seed=seed).to(device)
        else:
            raise ValueError(f"kind phai la 'lstm' hoac 'mlp', nhan: {kind}")

        self.H_mid = 0.0
        self.H_span = 1.0
        self.Q_scale = 1.0
        self.dH_scale = 1.0
        self.fitted = False
        self.train_samples = 0

    def _set_scales(self, H_in, Q_in, dH):
        self.H_mid = float(np.mean(H_in))
        self.H_span = float(np.std(H_in) + 1e-9)
        self.Q_scale = float(np.abs(Q_in).max() + 1e-9)
        self.dH_scale = float(np.abs(dH).max() + 1e-9)

    def _features(self, H, Q):
        h = (np.asarray(H, dtype=float) - self.H_mid) / self.H_span
        q = np.asarray(Q, dtype=float) / self.Q_scale
        return np.concatenate([np.atleast_2d(h), np.atleast_2d(q)], axis=1)

    def fit(self, data, n_iters=2000, batch_size=256, lr=1e-3, verbose=False,
            n_samples=None):
        H_in, Q_in, dH = data['H_in'], data['Q_in'], data['dH']
        if n_samples is not None and n_samples < len(H_in):
            idx = np.random.RandomState(self.seed).choice(len(H_in), n_samples,
                                                          replace=False)
            H_in, Q_in, dH = H_in[idx], Q_in[idx], dH[idx]
        self.train_samples = len(H_in)
        self._set_scales(H_in, Q_in, dH)

        X = torch.tensor(self._features(H_in, Q_in), dtype=torch.float32, device=self.device)
        Y = torch.tensor(dH / self.dH_scale, dtype=torch.float32, device=self.device)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.05)
        g = torch.Generator().manual_seed(self.seed)
        n = X.shape[0]
        losses = []
        for it in range(1, n_iters + 1):
            idx = torch.randint(0, n, (min(batch_size, n),), generator=g)
            opt.zero_grad()
            loss = torch.mean((self.net(X[idx]) - Y[idx]) ** 2)
            loss.backward()
            opt.step()
            sched.step()
            if it % 100 == 0:
                losses.append(float(loss.item()))
                if verbose and it % max(1, n_iters // 5) == 0:
                    print(f"    {self.kind} iter {it}/{n_iters} | loss {loss.item():.3e}")
        self.fitted = True
        return {'final_loss': losses[-1] if losses else float('nan'),
                'losses': losses, 'n_samples': self.train_samples}

    def predict(self, H_now, Q_source, dt):
        H_now = np.asarray(H_now, dtype=float)
        if not self.fitted:
            return H_now.copy()
        Q = np.atleast_1d(np.asarray(Q_source, dtype=float))
        if Q.shape[0] == 1:
            Q = np.full(self.n, Q[0])
        x = torch.tensor(self._features(H_now, Q), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dH = self.net(x).cpu().numpy()[0] * self.dH_scale
        return H_now + dH

    def describe(self):
        return {'name': self.name, 'kind': self.kind, 'fitted': self.fitted,
                'train_samples': self.train_samples, 'physics_informed': False}
