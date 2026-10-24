"""Kiem thu `_git_state()` — co `src_dirty` phai THUC SU bat khi src/ thay doi."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.experiments.exp2_ablation import _git_state

ROOT = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'],
                               cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
TRACKED = os.path.join(ROOT, 'src', 'agents', '__init__.py')
PROBE_IN = os.path.join(ROOT, 'src', 'validation', '_probe_git_state.tmp')
PROBE_OUT = os.path.join(ROOT, '_probe_git_state_outside.tmp')


def git_dirty_from_root():
    out = subprocess.check_output(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT)
    return bool(out.decode().strip())


def main():
    res = {}
    base = _git_state()[1]
    res['G1_baseline_matches_root'] = base == git_dirty_from_root()

    with open(TRACKED, 'rb') as f:
        original = f.read()
    try:
        with open(TRACKED, 'ab') as f:
            f.write(b'\n# probe check_git_state\n')
        res['G2_modified_tracked_file'] = _git_state()[1] is True
    finally:
        with open(TRACKED, 'wb') as f:
            f.write(original)

    try:
        with open(PROBE_IN, 'w') as f:
            f.write('probe')
        res['G3_new_untracked_file'] = _git_state()[1] is True
    finally:
        if os.path.exists(PROBE_IN):
            os.remove(PROBE_IN)

    if base is False:
        try:
            with open(PROBE_OUT, 'w') as f:
                f.write('probe')
            res['G4_outside_src_ignored'] = _git_state()[1] is False
        finally:
            if os.path.exists(PROBE_OUT):
                os.remove(PROBE_OUT)
    else:
        print('  G4 bo qua: src/ dang co thay doi chua commit nen khong kiem duoc chieu am')

    res['restored'] = _git_state()[1] == base
    for k, v in res.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    ok = all(res.values())
    print('ALL_PASS' if ok else 'CO TEST TRUOT')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
