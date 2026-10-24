"""Hinh P4 (Appendix; tham do, hau nghiem): thac nuoc phan ra khoang chenh oracle -> cam bien, hai chuoi O1 va O0, v_raw va unmet."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
VL = ROOT / "manuscript/assets/vat_ly"
OUT = VL / f"plots/fig_p4_thac_nuoc_{LANG}.pdf"
DATA = VL / "provenance/fig_p4_thac_nuoc_vi_data.json"
CAPTION = VL / f"captions/fig_p4_thac_nuoc_{LANG}_caption.tex"
RES = ROOT / "results/phys/P4/p4.json"
INK, GRAY, GRID, LEVEL = "#17212B", "#586772", "#E3E6E8", "#9AA3AA"
UP, DOWN = "#e34948", "#1c5cab"
MM = 1 / 25.4


def L(vi, en):
    return en if LANG == "en" else vi


CHAINS = {
    "O1": {"title": L("Chuỗi O1b", "O1b chain"), "start": "O1a_oracle", "end": "O1B0",
           "steps": [("a->b", L("+2 đặc\ntrưng lịch\nsử", "+2 history\nfeatures")),
                     ("b->c", L("sai số đo\n(cảm biến,\nUKF)", "measurement\nerror (sensors,\nUKF)")),
                     ("c->d", L("lan can:\nbiên ước\nlượng", "guard:\nestimated\nbounds"))],
           "start_lbl": "O1a\noracle", "end_lbl": "O1bB0\n(Exp2)"},
    "O0": {"title": L("Chuỗi O0", "O0 chain"), "start": "v2_projection_only", "end": "O0B0",
           "steps": [("b->c", L("sai số đo\n(cảm biến,\nUKF)", "measurement\nerror (sensors,\nUKF)")),
                     ("c->d", L("lan can:\nbiên ước\nlượng", "guard:\nestimated\nbounds"))],
           "start_lbl": L("v2: O0\nđọc twin", "v2: O0\nreads twin"), "end_lbl": "O0B0\n(Exp2)"},
}
METRICS = {"v_raw": L("$v_{\\mathrm{raw}}$, đ.v.·h/ngày", "$v_{\\mathrm{raw}}$, p.u.·h/day"),
           "unmet_kWh": L("Thiếu lạnh $u$, kWh/ngày", "Unmet cooling $u$, kWh/day")}


def fmt(x, nd=2, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return (s if LANG == "en" else s.replace(".", ",")).replace("-", "−")


def panel(ax, r, ch, m):
    c = CHAINS[ch]
    muc, buoc = r["muc"], r["buoc"][ch]
    x, labels, rows = 0, [], []
    lv, (lo, hi) = muc[c["start"]][m]
    ax.bar(x, lv, width=0.62, color=LEVEL, zorder=2)
    ax.errorbar(x, lv, yerr=[[lv - lo], [hi - lv]], color=INK, lw=0.8, capsize=2.5, zorder=3)
    labels.append(c["start_lbl"]); rows.append({"cot": c["start"], "muc": lv, "ci95": [lo, hi]})
    cur, ytop = lv, hi
    for key, lbl in c["steps"]:
        x += 1
        d, (dlo, dhi) = buoc[key][m]
        ax.bar(x, d, bottom=cur, width=0.62, color=UP if d > 0 else DOWN, zorder=2)
        top = cur + d
        ax.errorbar(x, top, yerr=[[d - dlo], [dhi - d]], color=INK, lw=0.8, capsize=2.5, zorder=3)
        ax.plot([x - 1 + 0.31, x - 0.31], [cur, cur], color=GRAY, lw=0.5, ls=(0, (2, 2)), zorder=1)
        whisk = max(top + (dhi - d), cur, top)
        ytop = max(ytop, whisk)
        ax.annotate(fmt(d, sign=True), (x, whisk), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK, zorder=5)
        labels.append(lbl); rows.append({"buoc": key, "tu": buoc[key]["tu"], "den": buoc[key]["den"], "delta": d, "ci95": [dlo, dhi]})
        cur = top
    x += 1
    lv, (lo, hi) = muc[c["end"]][m]
    assert abs(lv - cur) < 1e-9, (ch, m, lv, cur)
    ax.plot([x - 1 + 0.31, x - 0.31], [cur, cur], color=GRAY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.bar(x, lv, width=0.62, color=LEVEL, zorder=2)
    ax.errorbar(x, lv, yerr=[[lv - lo], [hi - lv]], color=INK, lw=0.8, capsize=2.5, zorder=3)
    labels.append(c["end_lbl"]); rows.append({"cot": c["end"], "muc": lv, "ci95": [lo, hi]})
    o2 = muc["O2B0"][m][0]
    ax.axhline(o2, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(-0.55, o2, "O2B0", ha="left", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlim(-0.6, x + 0.7); ax.set_ylim(bottom=min(0, ax.get_ylim()[0]), top=max(ax.get_ylim()[1], 1.1 * ytop))
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: fmt(v, 1)))
    return rows, o2


def main():
    raw = RES.read_bytes()
    r = json.loads(raw)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 130 * MM), constrained_layout=True,
                             gridspec_kw={"width_ratios": [5, 4]})
    out, tag = {}, iter("abcd")
    for i, m in enumerate(METRICS):
        for j, ch in enumerate(CHAINS):
            ax = axes[i, j]
            rows, o2 = panel(ax, r, ch, m)
            ax.set_title(f"({next(tag)}) {CHAINS[ch]['title']} · {METRICS[m]}", loc="left", fontsize=7.5, color=INK)
            if j == 0:
                ax.set_ylabel(METRICS[m], color=INK)
            out[f"{ch}_{m}"] = {"cot": rows, "O2B0": o2}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LEVEL, UP, DOWN)]
    fig.legend(handles, L(["mức của ô (CI95)", "bước làm tăng (tệ hơn)", "bước làm giảm (tốt hơn)"],
                          ["cell level (CI95)", "step increases (worse)", "step decreases (better)"]), loc="outside lower center",
               ncol=3, frameon=False, fontsize=7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)

    if LANG == "en":
        CAPTION.write_text(
            "\\caption{Decomposition of the gap from oracle observation to sensor-based observation (exploratory, post hoc; "
            "20 seeds, 28 evaluation days). Each step changes one factor: two added history features (O1b chain only), "
            "measurement error in the observation (twin $\\to$ sensors + UKF, guard still on the true bounds), then the guard on "
            "estimated bounds (the Exp2 cell). Grey bars: mean level of the first and last cell of each chain; floating bars: "
            "seed-paired difference of each step (red: increase, blue: decrease); whiskers: bootstrap CI95; dashed line: O2B0. "
            "The decomposition follows a single path and therefore depends on the order of the steps. In this configuration the "
            "increase in violations comes from measurement error; the guard on estimated bounds does not make it worse and "
            "even reduces violations (mechanism not tested).}\n", encoding="utf-8")
        print(f"Ghi {OUT.relative_to(ROOT)}")
        return
    DATA.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"nguon": str(RES.relative_to(ROOT)), "nguon_sha256": hashlib.sha256(raw).hexdigest(), "nhan": r.get("nhan"),
               "ghi_chu": "phan ra mot duong, phu thuoc thu tu; CI95 bootstrap ghep cap theo seed (2000 lan); mo ta, khong p-value",
               "panel": out}, open(DATA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    CAPTION.write_text(
        "\\caption{Phân rã khoảng chênh từ quan sát oracle sang quan sát qua cảm biến (thăm dò, hậu nghiệm; 20 seed, 28 ngày đánh giá). "
        "Mỗi bước đổi một yếu tố: thêm hai đặc trưng lịch sử (chỉ chuỗi O1), sai số đo trong quan sát (twin $\\to$ cảm biến + UKF, lan can "
        "vẫn dùng biên thật), rồi lan can dùng biên ước lượng (ô Exp2: O1bB0, O0B0). Cột xám: mức trung bình của ô đầu và cuối chuỗi; cột nổi: hiệu ghép cặp "
        "theo seed của từng bước (đỏ: tăng, xanh: giảm); thanh: CI95 bootstrap; vạch đứt: O2B0. Phân rã theo một đường duy nhất nên phụ thuộc "
        "thứ tự các bước. Trong cấu hình này, phần tăng vi phạm đến từ sai số đo; lan can dùng biên ước lượng không làm tệ thêm mà còn giảm "
        "vi phạm (cơ chế chưa kiểm).}\n",
        encoding="utf-8")
    print(f"Ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
