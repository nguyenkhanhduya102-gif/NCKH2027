"""Hinh P1: do dan hieu dung P_true / (A * dT(T_hx)) theo PHA SAT TAM, so voi UA danh dinh 150 W/(m2K)."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from phys.p1_sop import config as C

SRC = ROOT / "results/phys/P1/test/reference.json"
VL = ROOT / "manuscript/assets/vat_ly"
OUT = VL / f"plots/fig_p1_do_dan_{LANG}.pdf"
DATA = VL / "provenance/fig_p1_do_dan_vi_data.json"
CAPTION = VL / f"captions/fig_p1_do_dan_{LANG}_caption.tex"

H_ORDER = (500.0, 1000.0, 3000.0, float("inf"))
H_COLOR = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
H_LABEL = ("500", "1000", "3000", "∞")
INK, GRAY, GRID = "#17212B", "#586772", "#E3E6E8"
MM = 1 / 25.4

CATS = {
    "dis": [("rắn", "ran", None), ("có mặt pha", "mat_pha", None), ("lỏng\n(ngoài)", "long", False),
            ("lỏng\n(trần chặn)", "long", True)],
    "chg": [("lỏng", "long", None), ("có mặt pha", "mat_pha", None), ("rắn\n(ngoài)", "ran", False),
            ("rắn\n(trần chặn)", "ran", True)],
}
TITLE = {"dis": "(a) Xả: nhiệt đi vào bể qua lớp sát tấm", "chg": "(b) Nạp: nhiệt đi ra khỏi bể qua lớp sát tấm"}
YLABEL = r"Độ dẫn hiệu dụng $P/(A\,\Delta T)$, W/(m²K)"
EN = {"rắn": "solid", "có mặt pha": "front", "lỏng\n(ngoài)": "liquid\n(outside)", "lỏng\n(trần chặn)": "liquid\n(binding)",
      "lỏng": "liquid", "rắn\n(ngoài)": "solid\n(outside)", "rắn\n(trần chặn)": "solid\n(binding)",
      TITLE["dis"]: "(a) Discharge: heat enters through the plate layer",
      TITLE["chg"]: "(b) Charge: heat leaves through the plate layer",
      "Pha của vùng trao đổi nhiệt (5 mm sát tấm)": "Phase of the HX zone (5 mm next to the plate)",
      YLABEL: r"Effective conductance $P/(A\,\Delta T)$ (W m$^{-2}$ K$^{-1}$)",
      "UA danh định 150": "nominal UA 150",
      "Hệ số màng phía chất tải nhiệt, W/(m²K)": "Heat-transfer-fluid film coefficient (W m$^{-2}$ K$^{-1}$)"}


def tr(s):
    return EN.get(s, s) if LANG == "en" else s


def load_rows():
    if SRC.exists():
        raw = SRC.read_bytes()
    else:
        raw = gzip.open(str(SRC) + ".gz", "rb").read()
    d = json.loads(raw)
    return d, hashlib.sha256(raw).hexdigest()


def summarize(rows):
    out = {}
    for dirn, cats in CATS.items():
        for label, phase, bind in cats:
            for h in H_ORDER:
                k = []
                for r in rows:
                    if (r["direction"] != dirn or r["phase"] != phase or r["h_f"] != h or r["dT"] <= 0.1
                            or r["P_true"] < C.EPS_P[dirn]):
                        continue
                    is_bind = r["P_pred"] < C.BIND_FACTOR * C.P_MAX[dirn]
                    if bind is not None and is_bind != bind:
                        continue
                    k.append(r["P_true"] / r["dT"] * 1000.0 / C.A_TOTAL)
                key = f"{dirn}|{label}|{'inf' if math.isinf(h) else int(h)}"
                out[key] = ({"n": len(k), "median": float(np.median(k)), "p10": float(np.percentile(k, 10)),
                             "p90": float(np.percentile(k, 90))} if k else {"n": 0})
    return out


def main():
    d, sha = load_rows()
    rows = [r for r in d["rows"] if r["policy"] != "cuong_buc"]
    S = summarize(rows)

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 74 * MM), sharey=True, constrained_layout=True)
    off = np.linspace(-0.27, 0.27, len(H_ORDER))
    for ax, dirn in zip(axes, ("dis", "chg")):
        cats = CATS[dirn]
        ax.axvspan(len(cats) - 1.5, len(cats) - 0.5, color="#F2F4F5", zorder=0, lw=0)
        for i, (label, _ph, _b) in enumerate(cats):
            for j, h in enumerate(H_ORDER):
                s = S[f"{dirn}|{label}|{'inf' if math.isinf(h) else int(h)}"]
                if not s["n"]:
                    continue
                x = i + off[j]
                ax.plot([x, x], [s["p10"], s["p90"]], color=H_COLOR[j], lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot(x, s["median"], "o", ms=4.6, color=H_COLOR[j], mec="white", mew=0.8, zorder=3)
        ax.axhline(C.UA_PER_AREA, color=INK, lw=1.0, ls=(0, (4, 2)), zorder=1)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([tr(c[0]) for c in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_yscale("log")
        ax.set_ylim(90, 2500)
        ax.set_yticks([100, 150, 200, 300, 500, 1000, 2000])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _p: f"{v:g}" if LANG == "en" else f"{v:g}".replace(".", ",")))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for t in ax.get_yticks():
            if t != C.UA_PER_AREA:
                ax.axhline(t, color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(tr(TITLE[dirn]), loc="left", fontsize=8, color=INK, fontweight="bold")
        ax.set_xlabel(tr("Pha của vùng trao đổi nhiệt (5 mm sát tấm)"), color=INK)
    axes[0].set_ylabel(tr(YLABEL))
    axes[1].text(len(CATS["chg"]) - 0.45, C.UA_PER_AREA * 0.93, tr("UA danh định 150"), ha="right", va="top", color=INK, fontsize=7)
    handles = [plt.Line2D([], [], marker="o", ls="-", lw=1.6, ms=4.6, color=c, mec="white") for c in H_COLOR]
    fig.legend(handles, [rf"$h_f$ = {l}" for l in H_LABEL], title=tr("Hệ số màng phía chất tải nhiệt, W/(m²K)"),
               loc="outside upper center", ncol=4, frameon=False, fontsize=7, title_fontsize=7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)

    if LANG == "en":
        CAPTION.write_text(
            "\\caption{Effective conductance $P/(A\\,\\Delta T)$ of the tank by phase of the 5~mm layer next to the plate, from "
            "the reference model R1 (Hanoi test set, one 120~s control step). Dots: median; bars: p10--p90; colour: "
            "heat-transfer-fluid film coefficient $h_f$. Light background (binding): region where the power ceiling is active and "
            "the plate layer is always in a pure phase; (outside): same phase but the ceiling does not bind. Dashed line: nominal "
            "UA of 150~W/(m$^2$K) used in the twin and the guard.}\n", encoding="utf-8")
        print(f"Ghi {OUT.relative_to(ROOT)}")
        return
    json.dump({"nguon": str(SRC.relative_to(ROOT)), "nguon_sha256": sha, "git_hash_ket_qua": d.get("git_hash"),
               "data_fingerprint": d.get("data_fingerprint"), "chinh_sach": "bo cuong_buc", "dT_min_K": 0.1,
               "UA_danh_dinh_W_m2K": C.UA_PER_AREA, "tom_tat": S}, open(DATA, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    CAPTION.write_text(
        "\\caption{Độ dẫn hiệu dụng $P/(A\\,\\Delta T)$ của bể theo pha của lớp 5~mm sát tấm, từ mô hình tham chiếu R1 "
        "(tập kiểm Hà Nội, một bước điều khiển 120~s). Điểm: trung vị; vạch: p10--p90; màu: hệ số màng phía chất tải nhiệt $h_f$. "
        "Nền nhạt (trần chặn): vùng trần công suất có hiệu lực, nơi lớp sát tấm luôn ở pha thuần; (ngoài): cùng pha nhưng trần "
        "không chặn. Đường đứt: UA danh định 150~W/(m$^2$K) "
        "dùng trong twin và lan can.}\n", encoding="utf-8")
    print(f"Ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
