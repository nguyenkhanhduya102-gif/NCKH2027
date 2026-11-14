"""Hàm dùng chung cho bảng/hình v3 (bản nháp)."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'manuscript/assets/v3'
TABLES, PLOTS, CAPTIONS, PROV = OUT / 'tables', OUT / 'plots', OUT / 'captions', OUT / 'provenance'
MS = ROOT / 'manuscript'
TECTONIC = Path(shutil.which('tectonic') or 'tectonic')
ZERO_TOL = 1e-9


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _git(*args):
    r = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    return r.stdout.strip()


def git_info(rel):
    """Commit cuối chạm tệp + tệp có khác bản commit không (bẩn/chưa theo dõi)."""
    last = _git('log', '-1', '--format=%h', '--', rel) or None
    st = _git('status', '--porcelain', '--', rel)
    return {'commit_cuoi': last, 'trang_thai': 'sach' if not st else st[:2].strip() or 'khac'}


def provenance(name, sources, extra=None, script=None):
    """Ghi provenance/<name>.json: script, HEAD, SHA-256 + git của từng nguồn."""
    d = {'tep': name, 'script': script, 'sinh_luc': datetime.now().isoformat(timespec='seconds'),
         'repo_head': _git('rev-parse', '--short', 'HEAD'),
         'lenh': f'python {script}' if script else None,
         'nguon': {r: {'sha256': sha256(r), **git_info(r)} for r in sorted(set(sources))}}
    if extra:
        d.update(extra)
    PROV.mkdir(parents=True, exist_ok=True)
    (PROV / f'{name}.json').write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    return d


def n(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    s = f'{abs(x):.{d}f}'.replace('.', '{,}')
    if float(f'{x:.{d}f}') == 0:
        return f'${s}$'
    if x < 0:
        return f'$-{s}$'
    return f'$+{s}$' if sign else f'${s}$'


def ci(c, d=3, sign=True):
    return f'[{n(c[0], d, sign)}; {n(c[1], d, sign)}]'


def p_(x):
    return n(x, 3) if x >= 0.001 else '$<0{,}001$'


def vn(x, d=2):
    """Số kiểu Việt dạng chữ thường (dùng trong matplotlib)."""
    return f'{x:.{d}f}'.replace('.', ',').replace('-', '−')


def dem_dau(values, tol=ZERO_TOL):
    v = np.asarray(values, float)
    return int((v < -tol).sum()), int((np.abs(v) <= tol).sum()), int((v > tol).sum())


def write_tex(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_table_pdf(tex: Path):
    sys.path.insert(0, str(ROOT / 'manuscript/assets/scripts'))
    import build_tables_pdf as B
    pdf_dir = TABLES / 'pdf'
    pdf_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(MS / 'values.tex', tmp / 'values.tex')
        pre = (MS / 'preamble.tex').read_text(encoding='utf-8')
        for k, v in B.FONT_FILES.items():
            pre = pre.replace(k, v)
        (tmp / 'preamble.tex').write_text(pre, encoding='utf-8')
        shutil.copy(tex, tmp / tex.name)
        (tmp / 'doc.tex').write_text(B.WRAP.replace('TABLE', tex.stem), encoding='utf-8')
        r = subprocess.run([str(TECTONIC), 'doc.tex'], cwd=tmp, capture_output=True, text=True,
                           encoding='utf-8', errors='replace')
        if r.returncode != 0 or not (tmp / 'doc.pdf').exists():
            print(f'[PDF LỖI] {tex.name}\n{r.stderr[-2000:]}')
            return False
        shutil.copy(tmp / 'doc.pdf', pdf_dir / f'{tex.stem}.pdf')
        print(f'[PDF] {pdf_dir.relative_to(ROOT) / (tex.stem + ".pdf")}')
        return True
