"""Phien ban PCRL cho cac script thi nghiem — MOT noi duy nhat quyet dinh duong dan."""
import os

from src.agents.pcrl_v2 import PCRL_VERSIONS
from src.evaluate import RESULTS_DIR

DEFAULT_VERSION = 'v1'


def add_version_args(ap):
    ap.add_argument('--pcrl-version', dest='pcrl_version', default=DEFAULT_VERSION,
                    choices=PCRL_VERSIONS,
                    help='Phien ban PCRL. v1 (mac dinh) = duong dan va dau tay cu; v2 = cay '
                         'results/v2/ rieng. Khong bao gio tron v1 voi v2.')
    ap.add_argument('--results-root', dest='results_root', default=None,
                    help='Goc cay ket qua (mac dinh: results/ cho v1, results/v2/ cho v2). Chi '
                         'dung cho A6/thu nghiem de khong ghi vao du lieu that.')


def results_root(version=DEFAULT_VERSION, override=None):
    if version not in PCRL_VERSIONS:
        raise ValueError(f'pcrl_version phai thuoc {PCRL_VERSIONS}, nhan {version!r}')
    if override:
        return os.path.abspath(override)
    return RESULTS_DIR if version == 'v1' else os.path.join(RESULTS_DIR, 'v2')


def tag_fingerprint(fp, version):
    """Them `pcrl_version` vao dau tay CHI khi khac v1 — dau tay v1 giu y nguyen tung byte, nen."""
    if version != DEFAULT_VERSION:
        fp['pcrl_version'] = version
    return fp


def checkpoint_version(model_path):
    """Phien ban ghi trong <model>.config.json; thieu khoa = checkpoint cu = v1."""
    from src.agents.pcrl_agent import PCRLAgent
    cfg = PCRLAgent.load_train_config(model_path) or {}
    return cfg.get('pcrl_version', DEFAULT_VERSION)
