"""Sơ đồ trạm lạnh HotelLarge--PCM (Hình A.1, Appendix A bài JES): trạm thuần, cảm biến, bộ điều khiển gộp một khối."""

import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1] == "en" else "vi"
PART = Path(__file__).resolve().parent.parent
OUT = PART / "diagrams"
W, H = 180.0, 114.0
MM = 1 / 25.4
C = {
    "blue": "#147DB3", "blue_bg": "#E9F5FB", "cyan": "#16A6B6",
    "cyan_bg": "#EAF9FA", "red": "#D75B47", "orange": "#E39A28",
    "orange_bg": "#FFF6E8", "purple": "#7355A5", "purple_bg": "#F3EEFA",
    "green": "#4B9361", "green_bg": "#EDF7F0", "gray": "#61707A",
    "gray_bg": "#F3F5F6", "brown": "#98683A", "brown_bg": "#F7F0E8",
    "ink": "#17212B",
}
FS = 8.6
FS_LAB = 8.6
FS_SM = 7.0
N_NODES, HX_NODES, SENSORS = 30, 6, (0, 3, 5, 15, 29)


def L(vi, en):
    return en if LANG == "en" else vi


def box(ax, x, y, w, h, text, fc, ec, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=C["ink"], linespacing=1.2, fontweight="bold" if bold else "normal", zorder=4)


def arrow(ax, start, end, color, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                linewidth=lw, linestyle=ls, color=color,
                                shrinkA=0, shrinkB=0, zorder=2))


def path(ax, pts, color, lw=1.4, ls="-", halo=False):
    """Đường gấp khúc chỉ gồm đoạn ngang/dọc, mũi tên ở đoạn cuối."""
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        assert x1 == x2 or y1 == y2, "đoạn phải ngang hoặc dọc"
    xs, ys = zip(*pts[:-1])
    if halo:
        ax.plot(list(xs) + [pts[-1][0]], list(ys) + [pts[-1][1]], color="white",
                lw=lw + 2.2, zorder=1.9, solid_capstyle="butt")
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, lw=lw, ls=ls,
            zorder=2, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color, lw, ls)


def label(ax, x, y, text, color, fs=FS_LAB, ha="center"):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va="center", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def lane(ax, y0, y1, title, color):
    ax.add_patch(FancyBboxPatch((1, y0), W - 2, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="white", edgecolor="#D3D9DE", linewidth=0.7, zorder=0))
    ax.text(3, y1 - 3.2, title, fontsize=FS, color=color, fontweight="bold", va="center")


def num(s):
    """Số trong nhãn: bản vi giữ dấu phẩy thập phân, bản en dùng dấu chấm và dấu phẩy hàng nghìn."""
    return s if LANG == "vi" else s.replace("2,96", "2.96").replace("2,17", "2.17").replace("12,69", "12.69") \
        .replace("1 069", "1,069").replace("11 345", "11,345")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    lane(ax, 75, 112, L("TẦNG 1 · ĐIỀU KHIỂN", "TIER 1 · CONTROL"), C["purple"])
    box(ax, 40, 84, 100, 18, L("BỘ ĐIỀU KHIỂN + LỚP KHẢ THI\n(xem Hình 1)", "CONTROLLER + FEASIBILITY LAYER\n(see Fig. 1)"),
        C["purple_bg"], C["purple"], bold=True)

    lane(ax, 40, 73, L("TẦNG 2 · CẤP LẠNH TRỰC TIẾP", "TIER 2 · DIRECT COOLING"), C["blue"])
    box(ax, 4, 44, 22, 17, L("LƯỚI\nĐIỆN", "GRID"), C["orange_bg"], C["orange"], bold=True)
    box(ax, 38, 44, 34, 17, num(L("CHILLER NỀN\n650 kW$_{\\mathrm{th}}$\nCOP 2,96", "BASE CHILLER\n650 kW$_{\\mathrm{th}}$\nCOP 2,96")),
        C["blue_bg"], C["blue"])
    box(ax, 82, 44, 28, 17, L("ỐNG GÓP\nNƯỚC LẠNH", "CHILLED-WATER\nHEADER"), C["gray_bg"], C["gray"])
    box(ax, 128, 44, 48, 17, num(L("HOTEL LARGE\n11 345 m², tải 24/7\nđỉnh ≈ 766 kW$_{\\mathrm{th}}$",
                                   "HotelLarge\n11 345 m², 24/7 load\npeak ≈ 766 kW$_{\\mathrm{th}}$")),
        C["brown_bg"], C["brown"])
    arrow(ax, (26, 52.5), (38, 52.5), C["orange"])
    label(ax, 32, 56.5, L("điện", "power"), C["orange"])
    arrow(ax, (72, 52.5), (82, 52.5), C["blue"], 1.8)
    arrow(ax, (110, 52.5), (128, 52.5), C["blue"], 1.8)
    label(ax, 119, 56.5, L("cấp lạnh", "cooling"), C["blue"])
    path(ax, [(140, 61), (140, 65), (65, 65), (65, 61)], C["red"], 1.3)
    label(ax, 101, 65, L("nước hồi", "return"), C["red"])

    lane(ax, 6, 37, L("TẦNG 3 · NẠP VÀ XẢ NGÂN HÀNG ĐÁ", "TIER 3 · ICE-BANK STORAGE"), C["cyan"])
    box(ax, 4, 9, 22, 17, L("LƯỚI\nĐIỆN", "GRID"), C["orange_bg"], C["orange"], bold=True)
    box(ax, 36, 9, 30, 17, num(L("MÁY LÀM ĐÁ\n195 kW$_{\\mathrm{th}}$\nCOP 2,17", "ICE CHILLER\n195 kW$_{\\mathrm{th}}$\nCOP 2,17")),
        C["cyan_bg"], C["cyan"])
    bx, by, bw, bh = 82, 9, 72, 20
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor=C["blue_bg"], edgecolor=C["cyan"], lw=1.0, zorder=3))
    ax.text(bx + bw / 2, by + bh - 2.8, L("NGÂN HÀNG ĐÁ PCM", "PCM ICE BANK"), ha="center", va="center",
            fontsize=FS, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(bx + bw / 2, by + bh - 6.6, num(L("47 mô-đun · 12,69 m³ · 1 069 kWh$_{\\mathrm{th}}$", "47 modules · 12,69 m³ · 1 069 kWh$_{\\mathrm{th}}$")),
            ha="center", va="center", fontsize=FS_LAB, color=C["ink"], zorder=4)
    sx0, sy0, sh = bx + 5.5, by + 4.4, 3.4
    nw = (bw - 8.5) / N_NODES
    ax.add_patch(Rectangle((bx + 3.6, sy0 - 0.6), 1.4, sh + 1.2, facecolor=C["gray"], edgecolor="none", zorder=4))
    for i in range(N_NODES):
        ax.add_patch(Rectangle((sx0 + i * nw, sy0), nw, sh, facecolor="#9FD3E6" if i < HX_NODES else "#DDF0F7",
                               edgecolor=C["blue"], lw=0.3, zorder=4))
    ax.add_patch(Rectangle((sx0, sy0), HX_NODES * nw, sh, facecolor="none", edgecolor=C["red"], lw=1.0, zorder=5))
    for n in SENSORS:
        cx = sx0 + (n + 0.5) * nw
        ax.add_patch(Circle((cx, sy0 + sh / 2), 0.75, facecolor=C["red"], edgecolor="white", lw=0.4, zorder=6))
        ax.text(cx, by + 2.2, str(n), ha="center", va="center", fontsize=FS_SM, color=C["red"], zorder=6)
    ax.text(sx0 + 22.0 * nw, by + 2.2, L("ô dày 25 mm", "25 mm cell"), ha="center", va="center",
            fontsize=FS_SM, color=C["gray"], zorder=6)
    ax.text(sx0, by + 9.7, L("vùng HX (0–5 mm)", "HX zone (0–5 mm)"), ha="left", va="center",
            fontsize=FS_SM, color=C["red"], zorder=6)
    ax.text(sx0 + N_NODES * nw, by + 9.7, L("● Pt100 (số nút)", "● Pt100 (node no.)"), ha="right", va="center",
            fontsize=FS_SM, color=C["red"], zorder=6)
    arrow(ax, (26, 17.5), (36, 17.5), C["orange"])
    label(ax, 31, 21.5, L("điện", "power"), C["orange"])
    arrow(ax, (66, 17.5), (82, 17.5), C["cyan"], 1.8)
    label(ax, 74, 22.5, L("nạp\n−5 °C", "charge\n−5 °C"), C["cyan"])
    path(ax, [(96, 29), (96, 44)], C["blue"], 1.8, halo=True)
    label(ax, 96, 32.2, L("xả ≤ 230 kW$_{\\mathrm{th}}$", "discharge ≤ 230 kW$_{\\mathrm{th}}$"), C["blue"])
    ax.add_patch(Circle((96, 38.6), 2.0, facecolor="white", edgecolor=C["ink"], lw=0.9, zorder=6))
    ax.text(96, 38.6, "E", ha="center", va="center", fontsize=FS_SM, fontweight="bold", color=C["ink"], zorder=7)
    label(ax, 99.2, 38.6, L("đồng hồ năng lượng", "energy meter"), C["ink"], fs=FS_SM, ha="left")

    path(ax, [(58, 84), (58, 61)], C["purple"], 1.0, "--", halo=True)
    label(ax, 57, 81, L("lệnh chiller", "chiller command"), C["purple"], ha="right")
    path(ax, [(140, 93), (178.5, 93), (178.5, 38.5), (140, 38.5), (140, 29)], C["purple"], 1.0, "--")
    label(ax, 160, 38.5, L("lệnh nạp/xả", "charge/discharge\ncommand"), C["purple"])
    path(ax, [(124, 29), (124, 78), (20, 78), (20, 93), (40, 93)], C["gray"], 1.0, "--", halo=True)
    label(ax, 92, 78, L("đo: 5 Pt100, đồng hồ năng lượng, tải, giá", "measured: 5 Pt100, meter, load, price"), C["gray"])

    y = 2.6
    items = [(4, C["blue"], L("dòng lạnh", "cooling"), "-"), (30, C["red"], L("nước hồi", "return"), "-"),
             (55, C["orange"], L("điện", "power"), "-"), (L(73, 76), C["purple"], L("lệnh điều khiển", "commands"), "--"),
             (L(110, 108), C["gray"], L("phép đo", "measurements"), "--")]
    for x, color, name, ls in items:
        ax.plot([x, x + 6], [y, y], color=color, lw=1.3, ls=ls)
        ax.text(x + 7.5, y, name, fontsize=FS_LAB, va="center", color=C["gray"])

    out = OUT / f"fig_plant_{LANG}.pdf"
    fig.savefig(out, facecolor="white")
    if preview := os.environ.get("FIG_PREVIEW"):
        fig.savefig(preview, dpi=200, facecolor="white")
    plt.close(fig)

    cap = L(
        r"\caption{Trạm lạnh mô phỏng: tòa HotelLarge (tải lạnh EnergyPlus, Hà Nội) và ngân hàng đá PCM. Tầng 2: chiller nền "
        r"650~kW$_{\mathrm{th}}$ (COP 2,96) cấp lạnh trực tiếp qua ống góp. Tầng 3: máy làm đá 195~kW$_{\mathrm{th}}$ (COP 2,17) "
        r"nạp bể ở $-5~^{\circ}$C; bể (47 mô-đun, 12,69~m$^3$, 1\,052~kWh$_{\mathrm{th}}$) xả tối đa 230~kW$_{\mathrm{th}}$ vào "
        r"ống góp. Trong bể: một ô tấm--PCM dày 25~mm chia 30 nút, nút 0 sát tấm; vùng trao đổi nhiệt (HX) là lớp 0--5~mm (nút "
        r"0--5, khung đỏ). Năm cảm biến Pt100 đặt tại nút 0, 3, 5 (vùng HX), 15 và 29; đồng hồ năng lượng đo công suất trên "
        r"đường xả. Tầng 1: bộ điều khiển và lớp khả thi theo SoP (chi tiết ở Hình~1) nhận các phép đo cùng tải và giá điện, phát "
        r"lệnh chiller nền và lệnh nạp/xả. Công suất tính theo nhiệt lạnh.}",
        r"\caption{Simulated cooling plant: the HotelLarge building (EnergyPlus cooling load, Hanoi) and the PCM ice bank. Tier 2: "
        r"a 650~kW$_{\mathrm{th}}$ base chiller (COP 2.96) supplies cooling directly through the chilled-water header. Tier 3: a "
        r"195~kW$_{\mathrm{th}}$ ice chiller (COP 2.17) charges the bank at $-5~^{\circ}$C; the bank (47 modules, 12.69~m$^3$, "
        r"1\,052~kWh$_{\mathrm{th}}$) discharges at most 230~kW$_{\mathrm{th}}$ into the header. Inside the bank: one 25~mm "
        r"plate--PCM cell discretised into 30 nodes, node 0 next to the plate; the heat-exchanger (HX) zone is the 0--5~mm layer "
        r"(nodes 0--5, red frame). Five Pt100 sensors sit at nodes 0, 3, 5 (HX zone), 15 and 29; an energy meter measures the "
        r"power on the discharge line. Tier 1: the controller and the SoP feasibility layer (detailed in Fig.~1) receive these "
        r"measurements together with load and electricity price, and issue the base-chiller and charge/discharge commands. "
        r"Powers are thermal (cooling) powers.}")
    (PART / "captions").mkdir(exist_ok=True)
    (PART / "captions" / f"fig_plant_{LANG}_caption.tex").write_text(cap + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
