"""Hinh P2: cong suat kha dung (SoP, mo hinh tham chieu R1) theo SoC, to mau theo nhiet do hien vung HX (T_hx)."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from phys.p2_map import config as C
from phys.p2_map import data as D

VL = ROOT / "manuscript/assets/vat_ly"
OUT = VL / f"plots/fig_p2_soc_sop_{LANG}.pdf"
DATA = VL / "provenance/fig_p2_soc_sop_vi_data.json"
CAPTION = VL / f"captions/fig_p2_soc_sop_{LANG}_caption.tex"
RES = ROOT / "results/phys/P2/p2_test.json"
INK, GRAY, GRID = "#17212B", "#586772", "#E3E6E8"
CMAP = LinearSegmentedColormap.from_list("thx", ["#1c5cab", "#b9b7b2", "#e34948"])
MM = 1 / 25.4


def fmt(x, nd=2):
    s = f"{x:.{nd}f}"
    return s if LANG == "en" else s.replace(".", ",")


def L(vi, en):
    return en if LANG == "en" else vi


def main():
    res = json.loads(RES.read_text(encoding="utf-8"))
    m = res["theo_h_f"]["1000"]["chinh_khong_cuong_buc"]
    rows, info = D.table("test", C.H_F_MAIN)
    rows = [r for r in rows if r["policy"] != C.FORCED_POLICY]
    k = {d: res["ket_luan_chinh"][d] for d in ("dis", "chg")}
    q = {d: m[d]["Q2_2_vung_chan"] for d in ("dis", "chg")}
    auc = m["dis"]["Q2_3"].get("AUC_G0")
    e = {d: (fmt(q[d]["metrics"]["G0"]["rmse_kW"], 0), fmt(q[d]["metrics"]["G0+G1"]["rmse_kW"], 1)) for d in ("dis", "chg")}
    title = L({
        "dis": f"(a) Xả\nchỉ SoC: sai {e['dis'][0]} kW · thêm $T_{{hx}}$: {e['dis'][1]} kW\nAUC(SoC) báo lúc chặn: {fmt(auc)}",
        "chg": f"(b) Nạp\nchỉ SoC: sai {e['chg'][0]} kW · thêm $T_{{hx}}$: {e['chg'][1]} kW\n"
               r"trần thật không chặn (SoP luôn > $P_{\max}$)",
    }, {
        "dis": f"(a) Discharge\nSoC only: error {e['dis'][0]} kW · with $T_{{hx}}$: {e['dis'][1]} kW\n"
               f"AUC(SoC) for binding: {fmt(auc)}",
        "chg": f"(b) Charge\nSoC only: error {e['chg'][0]} kW · with $T_{{hx}}$: {e['chg'][1]} kW\n"
               r"true ceiling never binds (SoP always > $P_{\max}$)",
    })

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 82 * MM), sharey=True, constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=6.0)
    edges = np.array(C.SOC_EDGES)
    summary = {}
    for ax, d in zip(axes, ("dis", "chg")):
        rr = [r for r in rows if r["direction"] == d]
        soc = np.array([r["soc"] for r in rr]); sop = np.array([r["SoP"] for r in rr]); thx = np.array([r["T_hx"] for r in rr])
        order = np.argsort(np.abs(thx))
        sc = ax.scatter(soc[order], sop[order], c=thx[order], cmap=CMAP, norm=norm, s=3, lw=0, alpha=0.6, rasterized=True)
        mids, med, p10, p90 = [], [], [], []
        for i in range(len(edges) - 1):
            sel = (soc >= edges[i]) & (soc < edges[i + 1])
            if sel.sum() >= C.MIN_BIN_N:
                mids.append((edges[i] + edges[i + 1]) / 2)
                med.append(np.median(sop[sel])); p10.append(np.quantile(sop[sel], 0.1)); p90.append(np.quantile(sop[sel], 0.9))
        ax.plot(mids, med, color=INK, lw=1.4, zorder=3)
        ax.plot(mids, p10, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3)
        ax.plot(mids, p90, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3)
        ax.axhline(C.P_MAX[d], color=INK, lw=1.0, zorder=2)
        ax.text(0.94 if d == "dis" else 0.06, C.P_MAX[d] + 35, rf"$P_{{\max}}$ {fmt(C.P_MAX[d], 0)} kW", ha="right" if d == "dis" else "left", va="bottom", fontsize=7, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0), zorder=4)
        ax.set_xlim(0.03, 0.97); ax.set_ylim(0, 2200)
        ax.set_xlabel(L("SoC (trạng thái tích trữ thật của twin)", "SoC (true state of charge of the twin)"), color=INK)
        ax.set_title(title[d], loc="left", fontsize=7.5, color=INK)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:.0f}" if LANG == "en" else f"{v:,.0f}".replace(",", " ")))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: fmt(v, 1)))
        summary[d] = {"n": len(rr), "khoang_SoC_giua": mids, "trung_vi_kW": med, "p10_kW": p10, "p90_kW": p90,
                      "frac_SoP_duoi_Pmax": float(np.mean(sop < C.P_MAX[d]))}
    axes[0].set_ylabel(L("Công suất khả dụng SoP (R1, $h_f$ = 1000), kW", "Available power SoP (R1, $h_f$ = 1000), kW"))
    cb = fig.colorbar(sc, ax=axes, location="right", shrink=0.85, pad=0.01)
    cb.set_label(L("$T_{hx}$: nhiệt độ hiện vùng HX (5 mm sát tấm), °C",
                   "$T_{hx}$: HX-zone temperature (5 mm at the plate), °C"), color=INK)
    cb.ax.tick_params(labelsize=7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)

    if LANG == "en":
        CAPTION.write_text(
            "\\caption{Available power of the tank (reference model R1, $h_f$ = 1000~W/(m$^2$K), one 120~s control step) versus "
            "SoC, Hanoi test set. Colour: current temperature of the 5~mm layer next to the plate. Solid line: median per SoC bin; "
            "dashed lines: p10 and p90; horizontal line: $P_{\\max}$. SoC indicates \\emph{when} the discharge ceiling may bind "
            "(SoP $< P_{\\max}$ occurs only at low SoC) but not \\emph{how large} the ceiling is: at the same SoC, SoP differs by "
            "hundreds of kW. In discharge, adding the plate-layer temperature brings the prediction error down to a few kW; in charge, "
            "the plate-layer temperature is not sufficient (P2-A not met, close to the threshold) and the true ceiling does not bind "
            "in simulated operation. Numbers in the panel headers: out-of-sample RMSE of the SoP prediction in the binding region "
            "($P_{\\mathrm{pred}} < 1.5\\,P_{\\max}$); AUC: discrimination by SoC of states with SoP $< P_{\\max}$.}\n",
            encoding="utf-8")
        print(f"Ghi {OUT.relative_to(ROOT)}")
        return
    src = (ROOT / "results/phys/P2/test/reference.json")
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest() if src.exists() else None
    DATA.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"nguon": "results/phys/P2/test/reference.json(.gz) + states.*", "nguon_sha256": src_sha,
               "ket_qua": str(RES.relative_to(ROOT)), "git_ket_qua": res.get("git_hash"),
               "p2_data_fingerprint": res.get("p2_data_fingerprint"), "h_f": C.H_F_MAIN, "chinh_sach": "bo cuong_buc",
               "ket_luan": k, "tom_tat": summary}, open(DATA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    CAPTION.write_text(
        "\\caption{Công suất khả dụng của bể (mô hình tham chiếu R1, $h_f$ = 1000~W/(m$^2$K), một bước điều khiển 120~s) theo SoC, "
        "tập kiểm Hà Nội. Màu: nhiệt độ hiện của lớp 5~mm sát tấm. Đường liền: trung vị theo khoảng SoC; đường đứt: p10 và p90; "
        "đường ngang: $P_{max}$. SoC báo được \\emph{khi nào} trần xả có thể chặn (SoP $< P_{max}$ chỉ xuất hiện ở SoC thấp), nhưng "
        "không báo được trần \\emph{là bao nhiêu}: ở cùng SoC, SoP chênh hàng trăm kW. Khi xả, thêm nhiệt độ sát tấm đưa sai số dự báo "
        "về vài kW; khi nạp, nhiệt độ sát tấm chưa đủ (P2-A không đạt, sát ngưỡng) và trần thật không chặn trong vận hành mô phỏng. "
        "Số trên tiêu đề: RMSE dự báo SoP ở vùng trần chặn ($P_{\\mathrm{pred}} < 1{,}5\\,P_{max}$), ngoài mẫu; AUC: SoC phân biệt trạng thái có "
        "SoP $< P_{max}$.}\n",
        encoding="utf-8")
    print(f"Ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
