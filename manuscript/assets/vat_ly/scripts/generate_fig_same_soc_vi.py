"""Two equal-SoC snapshots obtained from the current 1D PCM transition model."""

import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LANG = "en" if "--lang" in sys.argv and sys.argv[sys.argv.index("--lang")+1] == "en" else "vi"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.agents.env_config import BASE_ENV
from src.environment.pcm_env import PCMStorageEnv

TARGET_SOC = 0.30
COLORS = ("#167DA8", "#D17B2C")
INK = "#17212B"
GRAY = "#586772"
OUT = ROOT / f"manuscript/assets/vat_ly/diagrams/fig_same_soc_{LANG}.pdf"
DATA = ROOT / "manuscript/assets/vat_ly/provenance/fig_same_soc_vi_data.json"


def snapshot(action, initial_soc):
    env = PCMStorageEnv(dict(BASE_ENV, domain_randomization=False))
    env._set_soc_state(initial_soc)
    for step in range(1500):
        before = copy.deepcopy(env.pcm)
        soc_before = 1.0 - before.phase_fraction.mean()
        applied = env._project_action(action, soc_before)
        source = env._dispatch(applied, cooling_load=1000.0)["Q_source"]
        env.pcm.step(source, env.dt)
        if (1.0 - env.pcm.phase_fraction.mean() - TARGET_SOC) * action <= 0:
            lo, hi = 0.0, env.dt
            for _ in range(42):
                duration = (lo + hi) / 2.0
                candidate = copy.deepcopy(before)
                candidate.step(source, duration)
                if (1.0 - candidate.phase_fraction.mean() - TARGET_SOC) * action > 0:
                    lo = duration
                else:
                    hi = duration
            env.pcm = candidate
            break
    else:
        raise RuntimeError("Trajectory did not reach the target SoC")

    pcm = env.pcm
    soc = float(1.0 - pcm.phase_fraction.mean())
    assert abs(soc - TARGET_SOC) < 1e-9, soc
    assert np.all(np.isfinite(pcm.H)) and np.all(np.isfinite(pcm.T))
    crossings = np.flatnonzero(np.diff(pcm.phase_fraction > 0.5))
    assert len(crossings) == 1, "Expected a single f_liquid=0.5 contour"
    i = crossings[0]
    fraction = (0.5 - pcm.phase_fraction[i]) / (pcm.phase_fraction[i + 1] - pcm.phase_fraction[i])
    front_mm = float((pcm.x[i] + fraction * pcm.dx) * 1000)
    p_dis = float(env._project_action(1.0, soc) * env.P_discharge_max)
    p_ch = float(-env._project_action(-1.0, soc) * env.P_charge_max)
    assert 0 <= p_dis <= min(env.P_discharge_max, env.P_phys_max("discharge")) + 1e-8
    assert 0 <= p_ch <= min(env.P_charge_max, env.P_phys_max("charge")) + 1e-8
    return {
        "initial_soc": initial_soc, "history_action": action,
        "elapsed_s": step * env.dt + duration, "last_substep_s": duration,
        "soc": soc, "front_f_liquid_0_5_mm": front_mm,
        "x_mm": (pcm.x * 1000).tolist(), "H_J_m3": pcm.H.tolist(),
        "T_C": pcm.T.tolist(), "f_liquid": pcm.phase_fraction.tolist(),
        "hysteresis_melting": pcm.hysteresis.melting.tolist(),
        "T_hx_C": float(pcm.T[:env.n_hx].mean()),
        "P_phys_discharge_kW": float(env.P_phys_max("discharge")),
        "P_phys_charge_kW": float(env.P_phys_max("charge")),
        "P_projected_discharge_kW": p_dis, "P_projected_charge_kW": p_ch,
        "projected_discharge_action": p_dis / env.P_discharge_max,
        "UA_kW_K": env.UA_hx() / 1000,
        "T_return_C": env.T_return, "T_chiller_C": env.T_chiller,
        "hx_end_mm": env.n_hx * pcm.dx * 1000,
        "P_discharge_max_kW": env.P_discharge_max,
        "P_charge_max_kW": env.P_charge_max,
    }


def vn(value, digits=1):
    s = f"{value:.{digits}f}"
    return s if LANG == "en" else s.replace(".", ",")


def L(vi, en):
    return en if LANG == "en" else vi


def main():
    if LANG == "en":
        states = json.loads(DATA.read_text(encoding="utf-8"))["states"]
    else:
        states = [snapshot(-1.0, 0.05), snapshot(1.0, 0.95)]
    assert abs(states[0]["soc"] - states[1]["soc"]) < 1e-9
    assert states[0]["P_projected_discharge_kW"] > states[1]["P_projected_discharge_kW"] + 50
    sources = ["src/agents/env_config.py", "src/environment/pcm_env.py",
               "src/digital_twin/pcm_model.py", "src/digital_twin/hysteresis.py"]
    if LANG == "vi":
        DATA.write_text(json.dumps({
            "kind": "deterministic isolated-tank simulation; not policy evaluation",
            "target_soc": TARGET_SOC, "config": BASE_ENV,
            "conditions": {"dispatch_load_kW": 1000.0, "supervisor": False,
                           "domain_randomization": False, "dt_s": BASE_ENV["dt"],
                           "final_substep": "bisection to target SoC", "seed": "not used"},
            "sources_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
            "states": states,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": .65, "lines.linewidth": 1.5,
        "text.color": "#222222", "axes.labelcolor": "#222222",
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15))
    fig.subplots_adjust(left=.10, right=.98, bottom=.105, top=.88, wspace=.30, hspace=.50)
    labels = L(["A: sau nạp", "B: sau xả"], ["A: after charging", "B: after discharging"])
    styles = ["-", "--"]
    markers = ["o", "s"]
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", width=.65, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".9", linewidth=.5)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axvspan(0, states[0]["hx_end_mm"], color=".93", zorder=0)
        ax.set(xlim=(0, 25), xticks=[0, 5, 10, 15, 20, 25], xlabel="$x$ (mm)")
    handles = []
    for j, state in enumerate(states):
        args = dict(color=COLORS[j], ls=styles[j], marker=markers[j], ms=2.7,
                    markevery=3, markerfacecolor="white", markeredgewidth=.7)
        line, = axes[0, 0].plot(state["x_mm"], state["f_liquid"], label=labels[j], **args)
        handles.append(line)
        axes[0, 1].plot(state["x_mm"], np.array(state["H_J_m3"])/1e6, **args)
        axes[1, 0].plot(state["x_mm"], state["T_C"], **args)
        front = state["front_f_liquid_0_5_mm"]
        axes[0, 0].plot([front, front], [0, .5], color=COLORS[j], lw=.8, ls=":")
        axes[0, 0].plot(front, .5, marker="o", ms=4, color=COLORS[j])
        axes[0, 0].annotate(vn(front)+" mm", (front, .5), xytext=(6, -19 if j==0 else 13),
                            textcoords="offset points", color=COLORS[j], fontsize=8)
    axes[0, 0].axhline(.5, color=".55", ls=":", lw=.7, zorder=0)
    axes[0, 0].set(ylim=(-.02, 1.07), yticks=[0, .5, 1], ylabel=L("Tỷ phần lỏng $f_l$", "Liquid fraction $f_l$"))
    axes[0, 0].text(2.5, .70, L("vùng\nHX", "HX\nzone"), ha="center", va="center", fontsize=7.5, color=".4")
    axes[0, 1].set(ylim=(-15, 380), yticks=[0, 100, 200, 300], ylabel="$H$ (MJ/m$^3$)")
    axes[1, 0].set(ylim=(-1, 6), yticks=[0, 2, 4, 6], ylabel="$T$ (°C)")
    ax = axes[1, 1]
    for j, state in enumerate(states):
        values = [state["P_phys_discharge_kW"], state["P_projected_discharge_kW"]]
        ax.bar(j-.17, values[0], width=.30, facecolor="white", edgecolor=COLORS[j],
               hatch="///", linewidth=1.0, zorder=3)
        ax.bar(j+.17, values[1], width=.30, color=COLORS[j], linewidth=0, zorder=3)
        for dx, value in zip([-.17, .17], values):
            ax.text(j+dx, value+12, vn(value), ha="center", fontsize=7.5)
    ax.axhline(230, color=".4", ls="--", lw=.8)
    ax.text(.97, 268, L("Định mức 230 kW", "Rated 230 kW"), transform=ax.get_yaxis_transform(),
            ha="right", fontsize=7.1, color=".4")
    ax.set(xticks=[0, 1], xticklabels=["A", "B"], xlim=(-.55, 1.55),
           ylim=(0, 650), yticks=[0, 200, 400, 600], ylabel=L("Công suất xả (kW)", "Discharge power (kW)"))
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple
    hatched = tuple(Patch(facecolor="white", edgecolor=c, hatch="///", lw=1.0) for c in COLORS)
    solid = tuple(Patch(facecolor=c) for c in COLORS)
    ax.legend([hatched, solid], ["$P_{\\mathrm{phys}}$", L("Sau chiếu", "Projected")],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
              loc="upper right", frameon=False, fontsize=9, handlelength=2.6)
    for ax, title in zip(axes.flat, L(["(a) Phân bố pha", "(b) Phân bố enthalpy",
                                      "(c) Trường nhiệt độ", "(d) Giới hạn công suất"],
                                     ["(a) Phase distribution", "(b) Enthalpy distribution",
                                      "(c) Temperature field", "(d) Power limit"])):
        ax.set_title(title, loc="left", pad=7, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.44, .985),
               ncol=2, frameon=False, handlelength=2.7, columnspacing=2)
    fig.text(.91, .955, f"SoC = {vn(TARGET_SOC, 2)}", ha="right", va="center", fontsize=9)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    if preview := os.environ.get("FIG_PREVIEW"):
        fig.savefig(preview, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT)
    for s in states:
        print(f"SoC={s['soc']:.12f}; front={s['front_f_liquid_0_5_mm']:.3f} mm; "
              f"P_dis_projected={s['P_projected_discharge_kW']:.3f} kW")


if __name__ == "__main__":
    main()
