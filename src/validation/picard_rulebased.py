"""Share of Picard steps that need sub-stepping, and still above tolerance after it, on rule-based trajectories."""
import io, sys, os, json, contextlib, datetime, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
with contextlib.redirect_stdout(io.StringIO()):
    from src.evaluate import (make_env, make_rulebased_policy, make_rulebased_spreading_policy,
                              EVAL_DAYS, EVAL_T_INIT, EVAL_SOC_INIT)


def main():
    out = {}
    for safety in (False, True):
        for name, pol in (('RuleBased', make_rulebased_policy()),
                          ('RuleBased-Spr', make_rulebased_spreading_policy())):
            with contextlib.redirect_stdout(io.StringIO()):
                env = make_env(safety=safety)
            n = sub = unres = maxp = 0
            for day in EVAL_DAYS:
                obs, info = env.reset(seed=day, options={'day': day, 'T_init': EVAL_T_INIT,
                                                         'SoC_init': EVAL_SOC_INIT})
                done = False
                while not done:
                    a = float(np.clip(pol(env, obs, info), -1.0, 1.0))
                    obs, _r, term, trunc, info = env.step(np.array([a]))
                    done = term or trunc
                    n += 1
                    sub += int(getattr(env.pcm, 'substeps_used', 1) > 1)
                    unres += int(bool(getattr(env.pcm, 'substep_unresolved', False)))
                    maxp += int(bool(getattr(env.pcm, 'maxprinciple_violated', False)))
            key = f"{name}{' + guardrail' if safety else ''}"
            out[key] = dict(steps=n, split=sub, split_pct=100 * sub / n,
                            unresolved=unres, unresolved_pct=100 * unres / n, maxprinciple=maxp)
            print(key, out[key], flush=True)
    try:
        git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True, cwd=ROOT).stdout.strip()
    except Exception:
        git = ''
    res = {'script': 'src/validation/picard_rulebased.py',
           'generated_at': datetime.date.today().isoformat(), 'git': git,
           'eval_days': len(EVAL_DAYS), 'results': out}
    os.makedirs(os.path.join(ROOT, 'results', 'validation'), exist_ok=True)
    with open(os.path.join(ROOT, 'results', 'validation', 'picard_rulebased.json'), 'w',
              encoding='utf-8', newline='\n') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
