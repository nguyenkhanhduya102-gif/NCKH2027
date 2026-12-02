"""Hinh P5 (lop kha thi theo SoP): (1) chan thua vs ty le lenh khong kha thi theo lan can; (2) lenh khong kha thi cua K0/K1/K2 theo bo dieu khien."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
VL = ROOT / "manuscript/assets/vat_ly"
OUT1 = VL / f"plots/fig_p5_chan_thua_{LANG}.pdf"
OUT2 = VL / f"plots/fig_p5_khong_kha_thi_{LANG}.pdf"
DATA = VL / "provenance/fig_p5_lop_kha_thi_vi_data.json"
CAP1 = VL / f"captions/fig_p5_chan_thua_{LANG}_caption.tex"
CAP2 = VL / f"captions/fig_p5_khong_kha_thi_{LANG}_caption.tex"
DET = ROOT / "results/phys/P5/p5_test_tat_dinh.json"
RL = ROOT / "results/phys/P5/p5_test_rl.json"
INK, GRAY, GRID = "#17212B", "#586772", "#E3E6E8"
GUARD_COLOR = {"UA": "#0072B2", "K1": "#D55E00", "K0": "#009E73", "K2": "#CC79A7", "tang": "#F0E442", "oracle": "#FFFFFF"}


def L(vi, en):
    return en if LANG == "en" else vi


GUARD_LABEL = L({"UA": "L-UA (hiện hành)", "K1": "L-K1 (theo bộ điều khiển)", "K0": "L-K0 (tĩnh)",
                 "K2": "L-K2 (ACI)", "tang": "L-Tang (trần cố định)", "oracle": "L-oracle (trần thật)"},
                {"UA": "L-UA (current)", "K1": "L-K1 (per controller)", "K0": "L-K0 (static)",
                 "K2": "L-K2 (ACI)", "tang": "L-Tang (fixed ceiling)", "oracle": "L-oracle (true ceiling)"})
JIT = {"oracle": 0.0, "tang": 1.0, "K0": 2.0, "K1": 3.0, "K2": 4.0, "UA": 5.0}
CTRL_MARK = {"rulebased": "o", "spreading": "s", "mpc": "^", "rl": "D"}
CTRL_LABEL = {"rulebased": "RuleBased", "spreading": "RuleBased-Spr", "mpc": "MPC",
              "rl": L("RL (O1b, 10 seed)", "RL (O1b, 10 seeds)")}
SCEN = L({"S1": "S1 dịch tải thường", "S2a": "S2a HX × 0,5", "S2b": "S2b HX × 0,35", "S3": "S3 quá tải 130 %"},
         {"S1": "S1 load shifting", "S2a": "S2a HX × 0.5", "S2b": "S2b HX × 0.35", "S3": "S3 130 % overload"})
MM = 1 / 25.4
LIM = 7.0


def fmt(x, nd=1):
    s = f"{x:.{nd}f}"
    return s if LANG == "en" else s.replace(".", ",")


def style(ax):
    ax.grid(color=GRID, lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def collect():
    det = json.loads(DET.read_bytes())
    rl = json.loads(RL.read_bytes())
    rows = []
    for sc in SCEN:
        for c in ("rulebased", "spreading", "mpc"):
            for g in ("UA", "tang", "K0", "K1", "K2", "oracle"):
                m = det["o"][sc][c][g]["dis"]
                rows.append({"kich_ban": sc, "bo": c, "lan_can": g, "chan_thua_kWh_ngay": m["chan_thua_kWh_ngay"],
                             "khong_kha_thi_pct": 100 * m["khong_kha_thi"], "ci": None})
        t = rl["theo_kich_ban"][sc]["tom_tat"]
        for g in ("UA", "K0", "K1", "K2", "oracle"):
            ob, inf = t[g]["ob_dis"], t[g]["inf_dis"]
            rows.append({"kich_ban": sc, "bo": "rl", "lan_can": g, "chan_thua_kWh_ngay": ob["mean"], "khong_kha_thi_pct": 100 * inf["mean"],
                         "ci": {"chan_thua": [ob["ci95_low"], ob["ci95_high"]], "khong_kha_thi_pct": [100 * inf["ci95_low"], 100 * inf["ci95_high"]]}})
    return rows, det, rl


def fig1(rows):
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 66 * MM), constrained_layout=True)
    for ax, sc in zip(axes, SCEN):
        span = max(r["chan_thua_kWh_ngay"] for r in rows if r["kich_ban"] == sc)
        for r in (r for r in rows if r["kich_ban"] == sc):
            x0, y = r["chan_thua_kWh_ngay"], r["khong_kha_thi_pct"]
            x = x0 + (0.012 * span * JIT[r["lan_can"]] if x0 < 0.03 * span else 0.0)
            if r["ci"]:
                ax.errorbar(x, y, xerr=[[max(0.0, x0 - max(0, r["ci"]["chan_thua"][0]))], [max(0.0, r["ci"]["chan_thua"][1] - x0)]],
                            yerr=[[y - max(0, r["ci"]["khong_kha_thi_pct"][0])], [r["ci"]["khong_kha_thi_pct"][1] - y]],
                            fmt="none", ecolor=GRAY, elinewidth=0.6, capsize=0, zorder=2)
            ax.scatter(x, y, s=30, marker=CTRL_MARK[r["bo"]], color=GUARD_COLOR[r["lan_can"]], edgecolor=INK, lw=0.5, zorder=3)
        ax.axhline(LIM, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(-0.1, 100)
        ax.set_yticks([0, 1, 2, 5, 10, 20, 50, 100])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.set_xlim(left=-0.04 * span)
        ax.set_title(f"({'abcd'[list(SCEN).index(sc)]}) {SCEN[sc]}", loc="left", fontsize=8, color=INK, fontweight="bold")
        ax.set_xlabel(L("Chặn thừa (kWh/ngày)", "Over-curtailment (kWh/day)"), color=INK)
        style(ax)
    axes[0].set_ylabel(L("Lệnh xả không khả thi\n(%, thang symlog)", "Infeasible discharge\ncommands (%, symlog)"))
    axes[0].text(axes[0].get_xlim()[1], LIM * 1.08, "α + 2 = 7 %", ha="right", va="bottom", fontsize=7, color=INK)
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=GUARD_COLOR[g], mec=INK, mew=0.5, label=GUARD_LABEL[g]) for g in GUARD_COLOR]
    h += [Line2D([], [], ls="", marker=CTRL_MARK[c], ms=5, mfc="white", mec=INK, mew=0.7, label=CTRL_LABEL[c]) for c in CTRL_MARK]
    fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    fig.savefig(OUT1)
    plt.close(fig)


def fig2(rows):
    fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 58 * MM), constrained_layout=True, sharey=True)
    guards, ctrls, w = ("K0", "K1", "K2"), ("rulebased", "spreading", "mpc", "rl"), 0.26
    for ax, sc in zip(axes, SCEN):
        for i, c in enumerate(ctrls):
            for j, g in enumerate(guards):
                r = next(r for r in rows if r["kich_ban"] == sc and r["bo"] == c and r["lan_can"] == g)
                x = i + (j - 1) * w
                v, top = r["khong_kha_thi_pct"], 20.5
                cat = v > 22
                ax.bar(x, top if cat else v, w * 0.9, color=GUARD_COLOR[g], edgecolor="white", lw=0.4, zorder=3,
                       label=GUARD_LABEL[g] if (i == 0 and sc == "S1") else None)
                if r["ci"]:
                    lo, hi = r["ci"]["khong_kha_thi_pct"]
                    ax.plot([x, x], [max(0, lo), min(hi, top) if cat else hi], color=INK, lw=0.6, zorder=4)
                if cat:
                    yb = top - 2.2
                    ax.plot([x - w * 0.65, x + w * 0.65], [yb - 0.35, yb + 0.35], color="white", lw=4.0, solid_capstyle="butt", zorder=5)
                    for dy in (-0.55, 0.55):
                        ax.plot([x - w * 0.65, x + w * 0.65], [yb - 0.35 + dy, yb + 0.35 + dy], color=INK, lw=0.8, zorder=6)
                    ax.text(x, top + 0.3, f"{fmt(v, 0)} %", ha="center", va="bottom", fontsize=7, color=INK, zorder=6)
        ax.axhline(LIM, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.set_ylim(0, 24.5)
        ax.set_xticks(range(len(ctrls)))
        ax.set_xticklabels(["Rule", "Spr", "MPC", "RL"], fontsize=7)
        ax.set_title(f"({'abcd'[list(SCEN).index(sc)]}) {SCEN[sc]}", loc="left", fontsize=8, color=INK, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(L("Lệnh xả không khả thi (%)", "Infeasible discharge commands (%)"))
    axes[0].text(-0.45, LIM + 0.3, "7 %", ha="left", va="bottom", fontsize=7, color=INK)
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    fig.savefig(OUT2)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    rows, det, rl = collect()
    fig1(rows)
    fig2(rows)
    g = rl["ket_luan"]
    if LANG == "en":
        CAP1.write_text(
            "\\caption{SoP feasibility layer: over-curtailment and infeasible discharge commands by guard (simulation, 28-day Hanoi test "
            "set, plant $p1_{dir}$, $\\alpha$ = 5~\\%). Colour: guard; marker: controller (RL: mean of 10 seeds, bars: CI95). "
            "Over-curtailment: energy that the guard withholds below the true ceiling in the binding region; infeasible command: discharge "
            "command above the true ceiling by more than $\\varepsilon_P$. L-UA (current) issues no infeasible commands but over-curtails "
            "heavily; L-Tang does not over-curtail but 31--88~\\% of its commands cannot be executed; L-K1 reduces over-curtailment "
            f"relative to L-UA (deterministic controllers 48--93~\\% in S1--S2b; RL {fmt(100 * g['P5A_RL_giam_xa']['S1'], 0)}--"
            f"{fmt(100 * g['P5A_RL_giam_xa']['S2b'], 0)}~\\%) with at most 3.6~\\% infeasible commands. Points with "
            "over-curtailment near 0 are shifted slightly sideways to avoid overlap; full numbers are in the data file accompanying the "
            "figure.}\n", encoding="utf-8")
        CAP2.write_text(
            "\\caption{Guarantees of three calibration schemes per controller (simulation, test set, discharge). K0: static "
            "calibration on RuleBased; K1: iterated calibration on the trajectories of the controller itself; K2: adaptive conformal "
            "calibration driven by violations measured with the energy meter. Dashed line: $\\alpha$ + 2 percentage points. K0 and "
            "K1 stay $\\le$ 7~\\% for every controller and scenario (static calibration holds when calibrated on days from the same "
            "climate, with enough samples, on steps with a command). K2 keeps the violation rate over ALL commands near "
            "$\\alpha$ but exceeds the threshold in the binding region when that region is only a small share of commands (S1, "
            "S3; RL up to 40~\\%): a marginal guarantee does not replace a conditional one.}\n", encoding="utf-8")
        print("->", OUT1.relative_to(ROOT), OUT2.relative_to(ROOT))
        return
    DATA.write_text(json.dumps({"nguon": {"tat_dinh": str(DET.relative_to(ROOT)), "rl": str(RL.relative_to(ROOT)),
                                          "sha256_tat_dinh": hashlib.sha256(DET.read_bytes()).hexdigest()[:16],
                                          "sha256_rl": hashlib.sha256(RL.read_bytes()).hexdigest()[:16]},
                                "chieu": "xa", "alpha": 0.05, "nguong_pct": LIM, "diem": rows,
                                "ket_luan": {"tat_dinh": det["ket_luan"], "rl_gop": rl["ket_luan"]}}, ensure_ascii=False, indent=1), encoding="utf-8")
    g = rl["ket_luan"]
    CAP1.write_text(
        "\\caption{Lớp khả thi theo SoP: chặn thừa và lệnh xả không khả thi theo lan can (mô phỏng, tập kiểm 28 ngày Hà Nội, plant $p1_{dir}$, "
        "$\\alpha$ = 5~\\%). Màu = lan can; hình = bộ điều khiển (RL: trung bình 10 seed, thanh = CI95). Chặn thừa = năng lượng mà lan can chặn dưới trần thật "
        "ở vùng chặn; lệnh không khả thi = lệnh xả vượt trần thật quá $\\varepsilon_P$. L-UA (hiện hành) không có lệnh không khả thi nhưng chặn thừa lớn; "
        "L-Tang không chặn thừa nhưng 31--88~\\% lệnh không thực hiện được; L-K1 giảm chặn thừa so với L-UA "
        f"(bộ tất định 48--93~\\% ở S1--S2b; RL {fmt(100 * g['P5A_RL_giam_xa']['S1'], 0)}--{fmt(100 * g['P5A_RL_giam_xa']['S2b'], 0)}~\\%) "
        "với lệnh không khả thi $\\le$ 3,6~\\%. Các điểm có chặn thừa gần 0 được dịch ngang nhẹ để khỏi chồng nhau; số liệu đầy đủ ở tệp dữ liệu kèm hình.}\n",
        encoding="utf-8")
    CAP2.write_text(
        "\\caption{Bảo đảm của ba cách hiệu chuẩn theo bộ điều khiển (mô phỏng, tập kiểm, chiều xả). K0: hiệu chuẩn tĩnh trên RuleBased; K1: hiệu chuẩn "
        "lặp trên quỹ đạo của chính bộ điều khiển; K2: conformal thích nghi theo vi phạm đo được bằng đồng hồ năng lượng. Đường đứt = $\\alpha$ + 2 điểm~\\%. "
        "K0 và K1 giữ $\\le$ 7~\\% ở mọi bộ điều khiển và kịch bản (hiệu chuẩn tĩnh không vỡ khi hiệu chuẩn trên ngày cùng khí hậu, đủ mẫu, trên bước có lệnh). "
        "K2 giữ tỷ lệ vi phạm trên MỌI lệnh gần $\\alpha$ nhưng vượt ngưỡng ở vùng chặn khi vùng chặn chỉ là một phần nhỏ số lệnh (S1, S3; RL tới 40~\\%): "
        "bảo đảm biên không thay được bảo đảm có điều kiện.}\n", encoding="utf-8")
    print("->", OUT1.relative_to(ROOT), OUT2.relative_to(ROOT), DATA.relative_to(ROOT))


if __name__ == "__main__":
    main()
