"""Hinh P3 (tra loi RQ3): sai so do do cua tran xa theo so cam bien, va lan can thuc te duoi loi mot cam bien vung HX."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Circle
import numpy as np

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from phys.p3_sensors import config as C

VL = ROOT / "manuscript/assets/vat_ly"
OUT = VL / f"plots/fig_p3_cam_bien_{LANG}.pdf"
DATA = VL / "provenance/fig_p3_cam_bien_vi_data.json"
CAPTION = VL / f"captions/fig_p3_cam_bien_{LANG}_caption.tex"
RES = ROOT / "results/phys/P3/p3_test.json"
INK, GRAY, GRID = "#17212B", "#586772", "#E3E6E8"
CAT = {"trong": "#2a78d6", "ca_hai": "#eb6834", "ngoai": "#1baf7a"}
EPS = r"$\varepsilon_P$"


def L(vi, en):
    return en if LANG == "en" else vi


CAT_LABEL = L({"trong": "chỉ trong vùng HX", "ca_hai": "trong + ngoài vùng HX", "ngoai": "chỉ ngoài vùng HX"},
              {"trong": "HX zone only", "ca_hai": "inside + outside HX zone", "ngoai": "outside HX zone only"})
BAR = {"mac_dinh": "#6250d6", "ba": "#a8327a", "hai": "#e87ba4"}
MM = 1 / 25.4
HX = set(C.HX_NODES)


def fmt(x, nd=1):
    s = f"{x:.{nd}f}"
    return s if LANG == "en" else s.replace(".", ",")


class HandlerRing(HandlerBase):
    """Vong rong trong chu giai, giu kieu net (lien/dut) cua vong tren hinh."""
    def __init__(self, lw, ls):
        super().__init__()
        self.lw, self.ls = lw, ls

    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        return [Circle((width / 2 - xd, height / 2 - yd), height * 0.55, fill=False, edgecolor=INK, lw=self.lw,
                       ls=self.ls, transform=trans)]


def placement(nodes):
    s = set(nodes)
    return "trong" if s <= HX else ("ngoai" if not (s & HX) else "ca_hai")


def main():
    raw = RES.read_bytes()
    res = json.loads(raw)
    sel = res["chon_tren_phat_trien"]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(180 * MM, 78 * MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
    axes = [fig.add_subplot(gs[0, 0]), None, fig.add_subplot(gs[0, 2])]
    axes[1] = fig.add_subplot(gs[0, 1], sharey=axes[0])
    eps = C.EPS_P["dis"]
    summary = {}
    names = L({"E1": "(a) UKF (bộ ước lượng của v3)", "E2": "(b) Nội suy trực tiếp"},
              {"E1": "(a) UKF (v3 estimator)", "E2": "(b) Direct interpolation"})
    for ax, est in zip(axes[:2], ("E1", "E2")):
        xa = res["theo_uoc_luong"][est]["xa"]
        pts = [v for v in xa.values() if v["fault"] is None and v["cls"] == "A"]
        rng = np.random.default_rng(0)
        for v in pts:
            n = len(v["nodes"]); x = n + rng.uniform(-0.18, 0.18)
            ax.scatter(x, v["rmse_do_kW"], s=26, color=CAT[placement(v["nodes"])], edgecolor="white", lw=0.6, zorder=3)
            if tuple(v["nodes"]) == tuple(sel[est]["P3A"]):
                ax.scatter(x, v["rmse_do_kW"], s=70, facecolor="none", edgecolor=INK, lw=1.1, zorder=4)
            if tuple(v["nodes"]) == tuple(C.DEFAULT):
                ax.scatter(x, v["rmse_do_kW"], s=70, facecolor="none", edgecolor=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=4)
        ax.axhline(eps, color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
        ax.set_yscale("log"); ax.set_ylim(1.5, 250)
        ax.set_yticks([2, 5, 10, 20, 50, 100, 200])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(range(1, 7)); ax.set_xlim(0.5, 6.5)
        ax.set_xlabel(L("Số cảm biến Pt100 (cấp A)", "Number of class-A Pt100 sensors"), color=INK)
        ax.set_title(names[est], loc="left", fontsize=8, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        summary[est] = {"bo": [{"nodes": v["nodes"], "rmse_do_kW": v["rmse_do_kW"], "ci": v.get("ci_rmse_do_kW"),
                                "dat": placement(v["nodes"])} for v in pts], "P3A_chon": sel[est]["P3A"],
                        "ket_luan": res["theo_uoc_luong"][est]["ket_luan_xa"]}
    axes[0].set_ylabel(L("RMSE sai số do đo trần xả, kW", "Measurement-induced RMSE\nof the discharge ceiling (kW)"))
    axes[0].text(6.4, eps * 0.82, f"{EPS} = {fmt(eps, 2)} kW", ha="right", va="top", fontsize=7, color=INK)
    plt.setp(axes[1].get_yticklabels(), visible=False)

    ax = axes[2]
    conds = ("khong_loi",) + C.FAULTS
    cond_lbl = L({"khong_loi": "không\nlỗi", "bias_am": "lệch\n−0,5 K", "bias_duong": "lệch\n+0,5 K", "mat": "mất\ncảm biến"},
                 {"khong_loi": "no\nfault", "bias_am": "bias\n−0.5 K", "bias_duong": "bias\n+0.5 K", "mat": "sensor\nloss"})
    series = []
    for est in ("E1", "E2"):
        det = res["theo_uoc_luong"][est]["ket_luan_xa"]["P3D_chi_tiet"]
        dkey = "n" + "-".join(map(str, C.DEFAULT))
        akey = "n" + "-".join(map(str, sel[est]["P3A"]))
        en = "UKF" if est == "E1" else L("nội suy", "interp.")
        series.append((f"{en} · {L('bộ v3', 'v3 set')}", det[dkey], "mac_dinh", est))
        series.append((f"{en} · {L('tối thiểu', 'minimal')} {{{', '.join(map(str, sel[est]['P3A']))}}}", det[akey],
                       "hai" if len(sel[est]["P3A"]) == 2 else "ba", est))
        if est == "E1":
            xa = res["theo_uoc_luong"]["E1"]["xa"]
            for nodes, row in ((sel["E1"]["P3A"], det[akey]), (C.DEFAULT, det[dkey])):
                k = "n" + "-".join(map(str, nodes)) + "_A"
                assert row == {c: xa[k if c == "khong_loi" else f"{k}_{c}"]["lan_can_vuot_eps"] for c in conds}, nodes
            det25 = {c: xa["n2-5_A" if c == "khong_loi" else f"n2-5_A_{c}"]["lan_can_vuot_eps"] for c in conds}
            series.append((f"{en} · {L('tối thiểu', 'minimal')} {{2, 5}}", det25, "hai", est))
    w = 0.15
    ymax = 70.0
    for i, (lbl, det, kind, est) in enumerate(series):
        for j, c in enumerate(conds):
            v = 100.0 * (det.get(c) or 0.0)
            top = ymax - 7.0
            ax.bar(j + (i - 2) * w, min(v, top) if v > ymax else v, w * 0.92, color=BAR[kind], hatch=("////" if est == "E2" else None),
                   edgecolor="white", lw=0.4, label=lbl if j == 0 else None, zorder=3)
            if v > ymax:
                xc = j + (i - 2) * w
                yb = top - 6.0
                ax.plot([xc - w * 0.7, xc + w * 0.7], [yb - 1.0, yb + 1.0], color="white", lw=4.0, solid_capstyle="butt", zorder=5)
                for dy in (-1.6, 1.6):
                    ax.plot([xc - w * 0.7, xc + w * 0.7], [yb - 1.0 + dy, yb + 1.0 + dy], color=INK, lw=0.8, zorder=6)
                ax.text(xc, top + 0.8, f"{fmt(v, 1 if 99.5 <= v < 100 else 0)} %", ha="center", va="bottom", fontsize=7,
                        color=INK, zorder=6)
    ax.axhline(100.0 * C.P3D_FRAC, color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.text(-0.45, 100.0 * C.P3D_FRAC + 0.8, L("ngưỡng\n5 %", "5 %\nthreshold"), ha="left", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([cond_lbl[c] for c in conds], fontsize=7)
    ax.set_ylim(0, ymax); ax.set_ylabel(L(f"Lan can vượt SoP thật quá {EPS}, % mẫu", f"Guard above true SoP by > {EPS}\n(% of samples)"))
    ax.set_title(L("(c) Lan can khi lỗi 1 cảm biến HX", "(c) One HX-sensor fault"), loc="left", fontsize=8, color=INK,
                 fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left", labelspacing=0.3)

    hs = [plt.Line2D([], [], marker="o", ls="", ms=5, color=c, mec="white") for c in CAT.values()]
    rings = [object(), object()]
    hs += rings
    fig.legend(hs, list(CAT_LABEL.values()) + L(["vòng liền: bộ ≤ 3 cảm biến tốt nhất", "vòng đứt: bộ 5 cảm biến của v3"],
                                                ["solid ring: best ≤ 3-sensor set", "dashed ring: 5-sensor set of v3"]),
               loc="outside lower center", ncol=3, frameon=False, fontsize=7,
               handler_map={rings[0]: HandlerRing(1.1, "-"), rings[1]: HandlerRing(0.8, (0, (2, 1.5)))})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)

    if LANG == "en":
        a1 = res["theo_uoc_luong"]["E1"]["ket_luan_xa"]
        CAPTION.write_text(
            "\\caption{Measuring the discharge ceiling with in-tank Pt100 sensors (simulation, Hanoi test set, binding region). "
            "(a)--(b) Measurement-induced error of the discharge ceiling versus number of sensors, 19 class-A placements; colour: "
            "placement strategy; solid ring: set of $\\le$ 3 sensors chosen on development data; dashed ring: 5-sensor set of v3; "
            "dashed line: $\\varepsilon_P$ = 1~\\% of $P_{\\max}$. "
            f"No set reaches $\\varepsilon_P$ (P3-A {'not met' if a1['P3A'] != 'dat' else 'met'}): errors of 5--8~kW, limited by "
            "the Pt100 tolerance; with direct interpolation, position matters more than number (P3-B met). (c) Share of samples "
            "in which the nominal guard sets the ceiling above the true power by more than $\\varepsilon_P$ (P3-D): the v3 set "
            "stays below 5~\\% for every single HX-sensor fault; the minimal sets exceed it when the plate-adjacent sensor is "
            "biased low or lost.}\n", encoding="utf-8")
        print(f"Ghi {OUT.relative_to(ROOT)}")
        return
    summary["P3D"] = {lbl: det for lbl, det, _k, _e in series}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"nguon": str(RES.relative_to(ROOT)), "nguon_sha256": hashlib.sha256(raw).hexdigest(), "git_ket_qua": res.get("git_hash"),
               "p3_data_fingerprint": res.get("p3_data_fingerprint"), "eps_P_kW": eps, "tom_tat": summary},
              open(DATA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    a1, a2 = summary["E1"]["ket_luan"], summary["E2"]["ket_luan"]
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    CAPTION.write_text(
        "\\caption{Đo trần xả bằng cảm biến Pt100 trong bể (mô phỏng, tập kiểm Hà Nội, vùng trần chặn). "
        "(a)--(b) Sai số do đo của trần xả theo số cảm biến, 19 bộ đặt cấp A; màu: chiến lược đặt; vòng liền: bộ $\\le$ 3 "
        "cảm biến chọn trên tập phát triển; vòng đứt: bộ 5 cảm biến của v3; đường đứt: $\\varepsilon_P$ = 1~\\% $P_{\\max}$. "
        f"Không bộ nào đạt $\\varepsilon_P$ (P3-A {'trượt' if a1['P3A'] != 'dat' else 'đạt'}): sai số 5--8~kW, giới hạn bởi "
        "dung sai Pt100; với nội suy trực tiếp, vị trí quan trọng hơn số lượng (P3-B đạt). (c) Tỷ lệ mẫu lan can danh định "
        "đặt trần cao hơn công suất thật quá $\\varepsilon_P$ (P3-D): bộ v3 dưới 5~\\% ở mọi lỗi một cảm biến vùng HX; bộ "
        "tối thiểu vượt khi cảm biến sát tấm lệch âm hoặc mất.}\n",
        encoding="utf-8")
    print(f"Ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
