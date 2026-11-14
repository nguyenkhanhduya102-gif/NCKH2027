"""Table of the six guardrails (P5, discharge, deterministic controllers) from the P5 figure data."""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

GOC = Path(__file__).resolve().parents[4]
NGUON = GOC / "manuscript/assets/vat_ly/provenance/fig_p5_lop_kha_thi_vi_data.json"
DICH = GOC / "manuscript/assets/vat_ly/tables/tab_p5_lan_can_vi.tex"

KICH_BAN = ["S1", "S2a", "S2b", "S3"]
BO = ["rulebased", "spreading", "mpc"]
LAN_CAN = [
    ("UA", r"L-UA\newline(hiện hành)"),
    ("tang", r"L-Tang \cite{tang2023icedcs}"),
    ("K0", r"L-K0 (tĩnh)"),
    ("K1", r"\textbf{L-K1}\newline\textbf{(theo bộ điều khiển)}"),
    ("K2", r"L-K2\newline(thích nghi)"),
    ("oracle", r"L-oracle\newline(cận trên)"),
]


def so(x, le):
    q = Decimal(1).scaleb(-le)
    s = str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP)).replace(".", "{,}")
    return "0" if float(x) == 0 else s


def khoang(gt, le):
    lo, hi = min(gt), max(gt)
    a, b = so(lo, le), so(hi, le)
    return a if a == b else f"{a}--{b}"


def main():
    d = json.loads(NGUON.read_text(encoding="utf-8"))
    o = {(p["kich_ban"], p["bo"], p["lan_can"]): p for p in d["diem"]}
    dong = []
    for ma, ten in LAN_CAN:
        cot = []
        le_ct = 0 if max(o[(kb, b, ma)]["chan_thua_kWh_ngay"] for kb in KICH_BAN for b in BO) >= 100 else 1
        for kb in KICH_BAN:
            ps = [o[(kb, b, ma)] for b in BO]
            ct = [p["chan_thua_kWh_ngay"] for p in ps]
            kkt = [p["khong_kha_thi_pct"] for p in ps]
            cot += [khoang(ct, le_ct), khoang(kkt, 1)]
        dong.append(f"{ten} & " + " & ".join(cot) + r" \\")
    dau = " & ".join(rf"\multicolumn{{2}}{{c}}{{{kb}{'$^{\\dagger}$' if kb == 'S3' else ''}}}" for kb in KICH_BAN)
    gach = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(KICH_BAN)))
    phu = " & ".join([r"$E_{\mathrm{over}}$ & $\rho_{\mathrm{inf}}$"] * len(KICH_BAN))
    tex = rf"""% SINH TỰ ĐỘNG bởi manuscript/assets/vat_ly/scripts/generate_tab_p5_lan_can_vi.py từ {NGUON.name} — không sửa tay.
\begin{{table}}[htbp]
\centering
\caption{{So sánh sáu lan can ở chiều xả (mô phỏng, đối tượng $\mathcal{{P}}_{{\mathrm{{dir}}}}$, tập kiểm tra 28 ngày Hà Nội, $\alpha=5\%$). Mỗi ô là khoảng giá trị trên ba bộ điều khiển tất định (RuleBased, RuleBased-Spr, MPC). $E_{{\mathrm{{over}}}}$: năng lượng bị chặn thừa trong vùng trần chặn (kWh/ngày), nhỏ là tốt; $\rho_{{\mathrm{{inf}}}}$: tỷ lệ lệnh xả trong vùng trần chặn vượt trần thật quá $\varepsilon_P$ (\%), nhỏ là tốt (\cref{{eq:chi-so-p5}}). Kịch bản: S1 dịch tải thường; S2a, S2b bộ trao đổi nhiệt thu nhỏ còn 0,5 và 0,35 diện tích; S3 tải 130\%. $^{{\dagger}}$S3 chỉ mô tả. Kết quả RL ở \cref{{fig:p5-chan-thua}}.}}
\label{{tab:p5-lan-can}}
\footnotesize\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{1.7cm}}{'cc' * len(KICH_BAN)}@{{}}}}
\toprule
Lan can & {dau} \\
{gach}
 & {phu} \\
\midrule
""" + "\n".join(dong) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    DICH.parent.mkdir(parents=True, exist_ok=True)
    DICH.write_text(tex, encoding="utf-8", newline="\n")
    print(f"Đã ghi {DICH.relative_to(GOC)}".encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
