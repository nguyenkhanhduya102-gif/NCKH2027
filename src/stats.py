import numpy as np

try:
    from scipy import stats as _sps
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def summarize(values, ci=True):
    v = np.asarray([x for x in np.asarray(values, dtype=float).ravel()
                    if np.isfinite(x)], dtype=float)
    n = v.size
    if n == 0:
        return {'mean': float('nan'), 'std': float('nan'), 'n': 0,
                'ci95_low': float('nan'), 'ci95_high': float('nan'),
                'median': float('nan'), 'min': float('nan'), 'max': float('nan')}
    mean = float(np.mean(v))
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    out = {'mean': mean, 'std': std, 'n': int(n),
           'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max())}
    if ci and n > 1:
        if _HAS_SCIPY:
            tcrit = float(_sps.t.ppf(0.975, n - 1))
        else:
            tcrit = 2.776 if n <= 5 else 2.262 if n <= 10 else 2.045
        half = tcrit * std / np.sqrt(n)
        out['ci95_low'], out['ci95_high'] = mean - half, mean + half
    else:
        out['ci95_low'] = out['ci95_high'] = mean
    return out


def fmt(summary, digits=1, unit=''):
    return f"{summary['mean']:.{digits}f} +- {summary['std']:.{digits}f}{unit}"


def wilcoxon_paired(a, b, alternative='two-sided'):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError(f"Wilcoxon can hai mang cung do dai: {a.size} vs {b.size}")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = a - b
    res = {'n_pairs': int(a.size), 'median_diff': float(np.median(d)) if d.size else float('nan')}

    if a.size < 6:
        res.update({'statistic': float('nan'), 'p_value': float('nan'),
                    'significant_005': False,
                    'note': f'Chi co {a.size} cap - qua it de Wilcoxon co y nghia '
                            f'(can >= 6 cap de p co the xuong duoi 0.05).'})
        return res
    if np.allclose(d, 0):
        res.update({'statistic': 0.0, 'p_value': 1.0, 'significant_005': False,
                    'note': 'Hai phuong phap cho ket qua giong het nhau tren moi cap.'})
        return res
    if not _HAS_SCIPY:
        res.update({'statistic': float('nan'), 'p_value': float('nan'),
                    'significant_005': False, 'note': 'Thieu scipy.'})
        return res

    st, p = _sps.wilcoxon(a, b, alternative=alternative, zero_method='wilcox')
    res.update({'statistic': float(st), 'p_value': float(p),
                'significant_005': bool(p < 0.05), 'note': ''})
    return res


def compare_methods(results_by_method, key, reference, alternative='two-sided'):
    if reference not in results_by_method:
        return {}
    ref = results_by_method[reference]
    out = {}
    for name, vals in results_by_method.items():
        if name == reference:
            continue
        out[name] = wilcoxon_paired(ref, vals, alternative=alternative)
        out[name]['metric'] = key
        out[name]['reference'] = reference
    return out


def improvement_pct(value, baseline):
    if not np.isfinite(baseline) or abs(baseline) < 1e-12:
        return float('nan')
    return float((baseline - value) / baseline * 100.0)


def holm_adjust(pvalues_by_name):
    """Hieu chinh Holm-Bonferroni cho mot HO gia thuyet (chot voi."""
    items = [(k, v) for k, v in pvalues_by_name.items()
             if v is not None and np.isfinite(v)]
    if not items:
        return {k: None for k in pvalues_by_name}
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, run_max = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        run_max = max(run_max, adj)
        out[k] = run_max
    for k, v in pvalues_by_name.items():
        out.setdefault(k, None)
    return out


def n_needed_for_power(sd, mcid, power=0.80, alpha=0.05, n_max=20, n_sim=4000, seed=0):
    """So seed toi thieu de dat `power` khi phat hien hieu ung `mcid`, voi SD ghep cap da do."""
    if not np.isfinite(sd) or sd <= 0:
        return None, float('nan')
    rng = np.random.default_rng(seed)
    delta = float(mcid) / float(sd)
    last = 0.0
    ladder = [n for n in (4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 50, 60)
              if n <= int(n_max)]
    for n in ladder:
        x = rng.normal(delta, 1.0, size=(n_sim, n))
        if not _HAS_SCIPY:
            return None, float('nan')
        rej = sum(_sps.wilcoxon(x[i], mode='exact' if n <= 12 else 'approx').pvalue < alpha
                  for i in range(n_sim))
        last = rej / n_sim
        if last >= power:
            return n, last
    return None, last
