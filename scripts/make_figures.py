#!/usr/bin/env python3
"""All result plots + Markdown tables for the report, from results/*.csv. Output: results/figures/"""
import csv, glob, os, shutil
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

R = os.path.expanduser("~/textureless-recon/results"); OUT = f"{R}/figures"; os.makedirs(OUT, exist_ok=True)
C = {"base": "#7f7f7f", "uniform": "#1f77b4", "gated": "#d62728"}
NAMES = {"base": "2DGS (no prior)", "uniform": "Uniform prior", "gated": "Gated prior (ours)"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
tables = []

def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=200)
    plt.close(fig); print("saved", name)

def md_table(title, header, rows):
    t = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    t += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    tables.append("\n".join(t) + "\n")

# ---------- DTU ----------
dtu = {}
for r in csv.DictReader(open(f"{R}/dtu_results.csv")):
    dtu[(r["tag"], r["scan"])] = {k: float(r[k]) for k in ("accuracy_mm", "completeness_mm", "chamfer_mm")}
def dtu_base(s):
    for tag in ("2dgs_baseline_rerun", "2dgs_baseline_colab", "2dgs_baseline"):
        if (tag, s) in dtu: return dtu[(tag, s)]
PAPER = {"24": .48, "37": .91, "40": .39, "55": .39, "63": 1.01, "65": .83, "69": .81, "83": 1.36, "97": 1.27, "105": .76, "106": .70, "110": 1.40, "114": .40, "118": .76, "122": .52}
lowtex = {r["scan"]: 100 * float(r["low_texture_fraction"]) for r in csv.DictReader(open(f"{R}/texture_nn/dtu_texture_ranking.csv"))}
SCANS8 = ["55", "40", "105", "24", "63", "83", "97", "65"]

rows = [[s, f"{lowtex[s]:.1f}%", f"{dtu_base(s)['chamfer_mm']:.3f}", f"{PAPER[s]:.2f}"] for s in SCANS8]
ours = np.mean([dtu_base(s)["chamfer_mm"] for s in SCANS8]); paper = np.mean([PAPER[s] for s in SCANS8])
rows.append(["**mean**", "", f"**{ours:.3f}**", f"**{paper:.2f}**"])
md_table("DTU: 2DGS baseline reproduction (Chamfer, mm)", ["scan", "low-texture %", "ours", "paper"], rows)

x = np.array([lowtex[s] for s in SCANS8]); y = np.array([dtu_base(s)["chamfer_mm"] for s in SCANS8])
rho, p = spearmanr(x, y)
xa = np.array([lowtex[s] for s in PAPER]); ya = np.array([PAPER[s] for s in PAPER]); rho_p, p_p = spearmanr(xa, ya)
fig, ax = plt.subplots(figsize=(5.6, 4))
ax.scatter(xa, ya, c="#bbbbbb", s=30, label=f"paper, 15 scans (ρ = {rho_p:.2f}, p = {p_p:.3f})")
ax.scatter(x, y, c=C["gated"], s=45, label=f"ours, 8 scans (ρ = {rho:.2f}, p = {p:.3f})")
for s, xi, yi in zip(SCANS8, x, y): ax.annotate(s, (xi, yi), textcoords="offset points", xytext=(4, 3), fontsize=8)
ax.set_xlabel("low-texture surface (% of object pixels)"); ax.set_ylabel("2DGS Chamfer distance (mm)")
ax.set_title("DTU: less texture → larger 2DGS error"); ax.legend(fontsize=8, frameon=False)
save(fig, "fig2_dtu_texture_vs_error")

cmp_scans = ["65", "83", "24", "55", "69"]
def m(tag, s): return dtu.get((tag, s), {}).get("chamfer_mm", np.nan)
vals = {"base": [dtu_base(s)["chamfer_mm"] for s in cmp_scans],
        "uniform": [m("uniform_l0.1", s) for s in cmp_scans[:4]] + [m("tune_uniform_l0.1_30k", "69")],
        "gated": [m("texture_l0.1", s) for s in cmp_scans[:4]] + [m("tune_texture_l0.1_30k", "69")]}
fig, ax = plt.subplots(figsize=(7, 3.8)); w = 0.26; xs = np.arange(len(cmp_scans))
for i, k in enumerate(["base", "uniform", "gated"]):
    ax.bar(xs + (i - 1) * w, vals[k], w, color=C[k], label=NAMES[k])
ax.set_xticks(xs); ax.set_xticklabels([f"scan{s}" + (" (held-out)" if s == "69" else "") for s in cmp_scans], fontsize=9)
ax.set_ylabel("Chamfer distance (mm)"); ax.set_title("DTU, 30k iterations, λ = 0.1"); ax.legend(frameon=False, fontsize=9)
save(fig, "fig3_dtu_method_comparison")
rows = [[s, f"{a:.3f}", f"{b:.3f}", f"{c:.3f}"] for s, a, b, c in zip(cmp_scans, vals["base"], vals["uniform"], vals["gated"])]
rows.append(["**mean (65, 83, 24, 55)**"] + [f"**{np.mean(vals[k][:4]):.3f}**" for k in ("base", "uniform", "gated")])
md_table("DTU: method comparison (Chamfer, mm; scan69 = held-out tuning scan)", ["scan", "2DGS", "uniform prior", "gated prior"], rows)

lams = [0.1, 0.5, 2.0]
u = [m(f"tune_uniform_l{l}_7k", "69") for l in lams]; g = [m(f"tune_texture_l{l}_7k", "69") for l in lams]; n0 = m("tune_noprior_7k", "69")
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.axhline(n0, color=C["base"], ls="--", label=NAMES["base"])
ax.plot(lams, u, "o-", color=C["uniform"], label=NAMES["uniform"]); ax.plot(lams, g, "o-", color=C["gated"], label=NAMES["gated"])
ax.set_xscale("log"); ax.set_xticks(lams); ax.set_xticklabels([str(l) for l in lams])
ax.set_xlabel("prior weight λ"); ax.set_ylabel("Chamfer distance (mm)"); ax.set_title("scan69, 7k iterations: robustness to λ")
ax.legend(frameon=False, fontsize=9); save(fig, "fig4_lambda_robustness")
md_table("DTU scan69 λ tuning (7k iterations, Chamfer, mm)", ["λ", "uniform", "gated"], [[l, f"{a:.3f}", f"{b:.3f}"] for l, a, b in zip(lams, u, g)] + [["no prior", f"{n0:.3f}", f"{n0:.3f}"]])

fb = [dtu_base(s)["chamfer_mm"] for s in SCANS8]; fg = [m("fuse_gated_m1", s) for s in SCANS8]; fu = [m("fuse_uniform_m1", s) for s in SCANS8]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); xs = np.arange(len(SCANS8))
for i, (k, v, lab) in enumerate([("base", fb, "2DGS (no fusion)"), ("gated", fg, "gated depth fusion"), ("uniform", fu, "uniform depth fusion")]):
    ax.bar(xs + (i - 1) * w, v, w, color=C[k], label=lab)
ax.set_xticks(xs); ax.set_xticklabels([f"scan{s}" for s in SCANS8], fontsize=9); ax.set_ylabel("Chamfer distance (mm)")
ax.set_title("Post-hoc monocular depth fusion always hurts; gating limits the damage"); ax.legend(frameon=False, fontsize=9)
save(fig, "fig5_posthoc_fusion")
rows = [[s, f"{a:.3f}", f"{b:.3f}", f"{c:.3f}"] for s, a, b, c in zip(SCANS8, fb, fg, fu)] + [["**mean**", f"**{np.mean(fb):.3f}**", f"**{np.mean(fg):.3f}**", f"**{np.mean(fu):.3f}**"]]
md_table("DTU: post-hoc depth fusion ablation (Chamfer, mm)", ["scan", "2DGS", "gated fusion", "uniform fusion"], rows)

# ---------- Replica ----------
rep = {}
for r in csv.DictReader(open(f"{R}/replica_results.csv")):
    rep[(r["tag"], int(r["level"]))] = {k: float(r[k]) for k in ("accuracy_cm", "completeness_cm", "chamfer_cm", "fscore_2cm", "fscore_5cm")}
LV = [100, 30, 10, 0]; TAGS = {"base": "baseline", "uniform": "uniform_l0.1", "gated": "texture_l0.1"}
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
for metric, ax, lab in [("chamfer_cm", axs[0], "Chamfer distance (cm) ↓"), ("fscore_5cm", axs[1], "F-score @ 5 cm ↑")]:
    for k, tag in TAGS.items():
        ax.plot(LV, [rep.get((tag, l), {}).get(metric, np.nan) for l in LV], "o-", color=C[k], label=NAMES[k], lw=2)
    ax.set_xlabel("texture level (%)"); ax.set_ylabel(lab); ax.invert_xaxis(); ax.set_xticks(LV)
axs[0].legend(frameon=False, fontsize=9); fig.suptitle("Replica room0: removing texture step by step (same geometry, cameras, lighting)", fontsize=11)
save(fig, "fig1_replica_texture_sweep")
for metric, title in [("chamfer_cm", "Chamfer, cm"), ("fscore_5cm", "F-score @ 5 cm"), ("accuracy_cm", "accuracy, cm"), ("completeness_cm", "completeness, cm")]:
    rows = [[f"{l}%"] + [f"{rep.get((TAGS[k], l), {}).get(metric, np.nan):.2f}" for k in TAGS] for l in LV]
    rows.append(["**mean**"] + [f"**{np.nanmean([rep.get((TAGS[k], l), {}).get(metric, np.nan) for l in LV]):.2f}**" for k in TAGS])
    md_table(f"Replica: {title}", ["texture", "2DGS", "uniform prior", "gated prior"], rows)

try:
    import open3d as o3d
    pts = [len(o3d.io.read_point_cloud(os.path.expanduser(f"~/textureless-recon/data/replica_render/room0_t{l:03d}/points3d.ply")).points) for l in LV]
    tau = 1.2163521751062945e-04
    low = [100 * np.mean(np.concatenate([np.load(f).ravel()[::7] for f in glob.glob(f"{R}/texture_replica/t{l:03d}/scores/*.npy")]) < tau) for l in LV]
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.3))
    axs[0].bar([f"{l}%" for l in LV], pts, color="#555555"); axs[0].set_ylabel("COLMAP triangulated points"); axs[0].set_title("matchable features")
    axs[1].bar([f"{l}%" for l in LV], low, color=C["gated"]); axs[1].set_ylabel("low-texture pixels (%)"); axs[1].set_title("texture measure"); axs[1].set_ylim(80, 95)
    for ax in axs: ax.set_xlabel("texture level")
    save(fig, "fig6_replica_pipeline_stats")
    md_table("Replica: pipeline statistics per texture level", ["texture", "COLMAP points", "low-texture pixels"], [[f"{l}%", p, f"{q:.1f}%"] for l, p, q in zip(LV, pts, low)])
except Exception as e:
    print("skipped fig6:", e)

for src, dst in [(f"{R}/replica_check/texture_levels_frame50.jpg", "replica_texture_levels.jpg"),
                 (sorted(glob.glob(f"{R}/texture_nn/scan105/vis/*.png"))[len(glob.glob(f'{R}/texture_nn/scan105/vis/*.png')) // 2] if glob.glob(f"{R}/texture_nn/scan105/vis/*.png") else "", "dtu_scan105_texture_map.png")]:
    if src and os.path.exists(src): shutil.copy(src, f"{OUT}/{dst}"); print("copied", dst)
open(f"{OUT}/tables.md", "w").write(f"# Results tables\n\nDTU texture-error correlation: ours ρ = {rho:.2f} (p = {p:.3f}, 8 scans); paper numbers ρ = {rho_p:.2f} (p = {p_p:.3f}, 15 scans)\n\n" + "\n".join(tables))
print("saved tables.md")
