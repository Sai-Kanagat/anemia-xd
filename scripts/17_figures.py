"""Main manuscript figures. Run after scripts 06-16."""
import os, sys, json, warnings
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); R = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
try:
    apply_figure_style(frame="open", sizes=(8, 7, 6))
except NameError:
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
    def panel_letter(ax, s, dx=-0.18, dy=1.02, **k):
        ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")
IT_C, IN_C, ACC, GREY = "#1f6fb4", "#d1792a", "#7a3b9a", "#8a8a8a"

M = pd.read_csv(f"{R}/manifests/EDA.csv"); M = M[M.analysable]
B = pd.read_csv(f"{R}/eda_baselines/metrics.csv")
PR = pd.read_csv(f"{R}/eda_baselines/preds.csv")
DA = pd.read_csv(f"{R}/incremental/delta_auroc.csv")
PS = pd.read_csv(f"{R}/calibration/prior_shift.csv")
FS = pd.read_csv(f"{R}/fewshot/fewshot.csv")
DC = pd.read_csv(f"{R}/triage/decision_curve.csv")
T1 = pd.read_csv(f"{R}/triage/triage_per_1000.csv")
HC = pd.read_csv(f"{R}/triage/hb_comparators.csv")
AB = pd.read_csv(f"{R}/ablations/transfer_by_arm.csv")
SP = pd.read_csv(f"{R}/ablations/site_predictability.csv")
MF = pd.read_csv(f"{R}/ablations/mask_forensics.csv")
GD = pd.read_csv(f"{R}/ghana_audit/residual_duplication.csv")
PRO = pd.read_csv(f"{R}/predicted_roi/metrics.csv")
LBL = {"EDA-IT": "Italy", "EDA-IN": "India"}
def dirlab(s, t): return f"{LBL[s]} to {LBL[t]}"

# ============================ Figure 1: cohorts and case mix ============================
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
ax = axes[0]
for d, c in (("EDA-IT", IT_C), ("EDA-IN", IN_C)):
    g = M[M.domain == d]
    ax.hist(g.hb, bins=np.arange(6.5, 18.5, 0.75), alpha=.6, color=c, label=f"{LBL[d]} (n={len(g)})")
ax.axvline(12, color=GREY, ls="--", lw=.8); ax.axvline(13, color=GREY, ls=":", lw=.8)
ax.text(12, ax.get_ylim()[1]*.97, " 12.0 women", fontsize=6, color=GREY, va="top")
ax.text(13, ax.get_ylim()[1]*.82, " 13.0 men", fontsize=6, color=GREY, va="top")
ax.set_xlabel("Laboratory haemoglobin (g/dL)"); ax.set_ylabel("Subjects"); ax.legend(frameon=False, fontsize=6)
ax.set_title("Haemoglobin by cohort"); panel_letter(ax, "a")

ax = axes[1]
for d, c in (("EDA-IT", IT_C), ("EDA-IN", IN_C)):
    g = M[M.domain == d]; dist = g.hb - g.who_threshold
    ax.hist(dist, bins=np.arange(-6, 6.5, .5), alpha=.6, color=c, label=LBL[d])
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("Haemoglobin minus the subject's own cut-off (g/dL)"); ax.set_ylabel("Subjects")
ax.set_title("India sits closer to the cut-off"); panel_letter(ax, "b")
for d, c, yy in (("EDA-IT", IT_C, .92), ("EDA-IN", IN_C, .80)):
    g = M[M.domain == d]; f1 = float((abs(g.hb - g.who_threshold) <= 1).mean())
    ax.text(.02, yy, f"{LBL[d]}: {f1:.0%} within 1 g/dL", transform=ax.transAxes, fontsize=6, color=c)

ax = axes[2]
prev = M.groupby("domain").y_bin.agg(["mean", "sum", "size"])
xs = np.arange(2)
ax.bar(xs, [prev.loc["EDA-IT", "mean"], prev.loc["EDA-IN", "mean"]], color=[IT_C, IN_C], width=.55)
for i, d in enumerate(["EDA-IT", "EDA-IN"]):
    ax.text(i, prev.loc[d, "mean"] + .02, f"{prev.loc[d,'mean']:.0%}\n{int(prev.loc[d,'sum'])}/{int(prev.loc[d,'size'])}",
            ha="center", fontsize=6)
ax.set_xticks(xs); ax.set_xticklabels([LBL["EDA-IT"], LBL["EDA-IN"]]); ax.set_ylim(0, .95)
ax.set_ylabel("Anaemia prevalence (WHO 2024)"); ax.set_title("Prevalence differs almost fourfold")
panel_letter(ax, "c")
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_cohorts.png"); plt.close(fig)

# ============================ Figure 2: transfer ============================
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
arms = ["colour", "dinov2", "age_sex", "colour+age_sex"]
nice = {"colour": "Colour statistics", "dinov2": "DINOv2 ViT-S (frozen)", "age_sex": "Age + sex only",
        "colour+age_sex": "Colour + age + sex"}
ax = axes[0]
sets = [("EDA-IT", "EDA-IT", "Within Italy", IT_C, "o"), ("EDA-IN", "EDA-IN", "Within India", IN_C, "o"),
        ("EDA-IN", "EDA-IT", "India to Italy", IT_C, "s"), ("EDA-IT", "EDA-IN", "Italy to India", IN_C, "s")]
for j, (s, t, lab, c, mk) in enumerate(sets):
    for i, a in enumerate(arms):
        r = B[(B.features == a) & (B.model == "logreg") & (B.source == s) & (B.target == t)]
        if not len(r): continue
        xpos = i + (j - 1.5) * .18
        ax.errorbar(xpos, r.auroc.iloc[0], yerr=[[r.auroc.iloc[0]-r.auroc_lo.iloc[0]], [r.auroc_hi.iloc[0]-r.auroc.iloc[0]]],
                    fmt=mk, ms=3.5, color=c, mfc=c if mk == "o" else "white", lw=.9, capsize=1.5,
                    label=lab if i == 0 else None)
ax.axhline(.5, color=GREY, lw=.7, ls=":"); ax.set_xticks(range(len(arms)))
ax.set_xticklabels([nice[a] for a in arms], rotation=22, ha="right")
ax.set_ylabel("AUROC (95% CI)"); ax.set_ylim(.35, 1.02)
ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left")
ax.set_title("Within cohort and transferred"); panel_letter(ax, "a")

ax = axes[1]
g = B[(B.setting == "transfer") & (B.model == "logreg") & B.features.isin(arms)].copy()
g["lab"] = [f"{nice[f]}\n{dirlab(s,t)}" for f, s, t in zip(g.features, g.source, g.target)]
g = g.sort_values("gap_auroc").reset_index(drop=True)
yv = np.arange(len(g))
ax.errorbar(g.gap_auroc, yv, xerr=[g.gap_auroc - g.gap_auroc_lo, g.gap_auroc_hi - g.gap_auroc],
            fmt="o", ms=3.5, color="k", lw=.9, capsize=1.5)
ax.axvline(0, color="k", lw=.8); ax.axvspan(-.05, .05, color=ACC, alpha=.10)
ax.text(0, -0.75, "0.05 margin", fontsize=6, color=ACC, ha="center", va="top")
ax.set_yticks(yv); ax.set_yticklabels(g.lab, fontsize=5.5)
ax.set_xlabel("Transfer AUROC minus within-cohort AUROC")
ax.set_title("Gaps cannot exclude a\nclinically important loss"); panel_letter(ax, "b")

ax = axes[2]
d = DA[DA.full == "colour+age_sex"].copy()
d["lab"] = [("Within " + LBL[t]) if s == t else dirlab(s, t) for s, t in zip(d.source, d.target)]
d = d.iloc[[0, 1, 2, 3]]
yv = np.arange(len(d))
cols = [IT_C if "Within Italy" in l else IN_C if "Within India" in l else GREY for l in d.lab]
ax.errorbar(d.delta_auroc, yv, xerr=[d.delta_auroc - d.delta_auroc_lo, d.delta_auroc_hi - d.delta_auroc],
            fmt="o", ms=4, color="k", lw=.9, capsize=1.5)
ax.axvline(0, color="k", lw=.8)
ax.set_yticks(yv); ax.set_yticklabels(d.lab, fontsize=6)
ax.set_xlabel("AUROC gain from adding the image\nto age and sex")
ax.set_title("The image helps within a cohort,\nnot across cohorts"); panel_letter(ax, "c")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_transfer.png"); plt.close(fig)

# ============================ Figure 3: calibration ============================
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
def reliability(ax, y, p, color, label, nb=5):
    o = np.argsort(p); bs = np.array_split(o, nb)
    xs = [p[b].mean() for b in bs if len(b)]; ys = [y[b].mean() for b in bs if len(b)]
    ax.plot(xs, ys, "o-", ms=3.5, lw=1.1, color=color, label=label)
for k, (s, t) in enumerate([("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]):
    ax = axes[k]
    g = PR[(PR.features == "colour") & (PR.model == "logreg") & (PR.source == s) & (PR.target == t)]
    y = g.y_bin.values.astype(int); p = g.pred_prob.values
    row = PS[(PS.features == "colour") & (PS.model == "logreg") & (PS.source == s) & (PS.target == t)]
    pi_s = float(row.prevalence_source.iloc[0]); pi_em = float(row.prevalence_target_em.iloc[0])
    def pc(pp, a, b):
        pp = np.clip(pp, 1e-6, 1 - 1e-6); u = pp * (b / a); v = (1 - pp) * ((1 - b) / (1 - a)); return u / (u + v)
    ax.plot([0, 1], [0, 1], ls="--", lw=.8, color=GREY)
    reliability(ax, y, p, "k", "No correction")
    reliability(ax, y, pc(p, pi_s, pi_em), ACC, "Prior correction, no labels")
    ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency" if k == 0 else "")
    ax.set_title(dirlab(s, t)); ax.legend(frameon=False, fontsize=6, loc="upper left")
    panel_letter(ax, "ab"[k])
ax = axes[2]
order = ["none", "prior_correction_saerens_em_label_free", "prior_correction_known_prevalence"]
onice = ["No correction", "Prior correction\n(no labels)", "Prior correction\n(prevalence known)"]
w = .35
for j, (s, t, c) in enumerate([("EDA-IT", "EDA-IN", IN_C), ("EDA-IN", "EDA-IT", IT_C)]):
    vals, los, his = [], [], []
    for o in order:
        r = PS[(PS.features == "colour") & (PS.model == "logreg") & (PS.source == s) & (PS.target == t) & (PS.correction == o)]
        vals.append(r.ece.iloc[0]); los.append(r.ece_lo.iloc[0]); his.append(r.ece_hi.iloc[0])
    xs = np.arange(3) + (j - .5) * w
    ax.bar(xs, vals, width=w, color=c, label=dirlab(s, t))
    ax.errorbar(xs, vals, yerr=[np.array(vals)-np.array(los), np.array(his)-np.array(vals)],
                fmt="none", ecolor="k", lw=.8, capsize=1.5)
fsk = FS[(FS.features == "colour") & (FS.model == "logreg") & (FS.k == 20) & (FS.recal == "intercept+slope")]
for j, (s, t, c) in enumerate([("EDA-IT", "EDA-IN", IN_C), ("EDA-IN", "EDA-IT", IT_C)]):
    v = fsk[(fsk.source == s) & (fsk.target == t)]
    if len(v): ax.plot([3 + (j - .5) * w], [v.ece.iloc[0]], marker="D", ms=4.5, color=c)
ax.set_xticks(range(4)); ax.set_xticklabels(onice + ["20 local labels\n(diamonds)"], fontsize=5.5)
ax.set_xlim(-.6, 3.6)
ax.set_ylabel("Expected calibration error"); ax.legend(frameon=False, fontsize=6, loc="upper right")
ax.set_title("Label-free correction works in one\ndirection only"); panel_letter(ax, "c")
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_calibration.png"); plt.close(fig)

# ============================ Figure 4: clinical utility ============================
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
for k, (s, t) in enumerate([("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]):
    ax = axes[k]
    d = DC[(DC.features == "colour") & (DC.model == "logreg") & (DC.source == s) & (DC.target == t)]
    ax.plot(d.threshold_prob, d.net_benefit_model, "-o", ms=2.5, lw=1.2, color=ACC, label="Image model")
    ax.plot(d.threshold_prob, d.net_benefit_refer_all, "--", lw=1, color=GREY, label="Refer everyone")
    ax.axhline(0, color="k", lw=.8, label="Refer no one")
    top = max(d.net_benefit_model.max(), d.net_benefit_refer_all.iloc[0]) + .06
    ax.set_ylim(min(-.35, d.net_benefit_model.min() - .05), top)
    ax.set_xlabel("Risk threshold"); ax.set_ylabel("Net benefit" if k == 0 else "")
    ax.set_title(dirlab(s, t)); ax.legend(frameon=False, fontsize=6)
    panel_letter(ax, "ab"[k])
ax = axes[2]
pub = [("HemoCue, venous\n(n=180)", -1.41, 1.55, GREY),
       ("HemoCue, capillary\n(n=180)", -1.44, 4.09, GREY),
       ("Masimo Pronto\n(n=152)", -2.5, 1.5, GREY),
       ("Smartphone conjunctiva,\ninternal test (n=435)", -4.73, 4.93, GREY)]
ours = []
for s, t in [("EDA-IN", "EDA-IT"), ("EDA-IT", "EDA-IN")]:
    r = HC[(HC.source == s) & (HC.target == t) & (HC.predictor == "colour_image_model")]
    ours.append((f"This study,\n{dirlab(s,t)}", r.loa_low.iloc[0], r.loa_high.iloc[0], ACC))
rowsf = pub + ours
for i, (lab, lo, hi, c) in enumerate(rowsf):
    ax.plot([lo, hi], [i, i], lw=2.6, color=c, solid_capstyle="butt")
    ax.plot([(lo + hi) / 2], [i], marker="|", ms=6, color="k")
ax.axvline(0, color="k", lw=.8)
ax.set_yticks(range(len(rowsf))); ax.set_yticklabels([r[0] for r in rowsf], fontsize=5.5)
ax.set_xlabel("95% limits of agreement with laboratory Hb (g/dL)")
ax.set_title("Agreement is far wider than\npoint-of-care devices"); panel_letter(ax, "c")
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_utility.png"); plt.close(fig)

# ============================ Figure 5: validation practice ============================
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
ax = axes[0]
gl = {"file_level_no_grouping": "Split by file\n(duplicates shared)", "dihedral_source_group": "Split by source image",
      "filename_stem_stricter": "Split by filename stem\n(strictest)"}
GD2 = GD.set_index("grouping").loc[list(gl)]
ax.bar(range(3), GD2.auroc_mean, yerr=GD2.auroc_sd, color=[ACC, GREY, GREY], width=.6, capsize=2)
for i, v in enumerate(GD2.auroc_mean): ax.text(i, v + .03, f"{v:.3f}", ha="center", fontsize=6)
ax.set_xticks(range(3)); ax.set_xticklabels([gl[g] for g in GD2.index], fontsize=5.5, rotation=18, ha="right")
ax.axhline(.5, color=GREY, ls=":", lw=.7); ax.set_ylim(0, 1.02)
ax.set_ylabel("AUROC, Ghana dataset"); ax.set_title("Duplicate images inflate AUROC")
panel_letter(ax, "a")

ax = axes[1]
mm = MF[MF.setting == "transfer"].copy()
mm["lab"] = [dirlab(s, t) for s, t in zip(mm.source, mm.target)]
xs = np.arange(len(mm)); w = .35
ax.bar(xs - w/2, mm.auroc_roi_none, width=w, color=ACC, label="Alpha-aware rule (correct)")
ax.bar(xs + w/2, mm.auroc_roi_naive_white_bg_rule, width=w, color=GREY, label="White-background rule (naive)")
ax.set_xticks(xs); ax.set_xticklabels(mm.lab, fontsize=6); ax.set_ylim(0, 1.0)
ax.set_ylabel("Transfer AUROC"); ax.legend(frameon=False, fontsize=5.5)
ax.set_title("A plausible masking choice\ncosts up to 0.24 AUROC", pad=8); panel_letter(ax, "b")

ax = axes[2]
an = {"roi_none": "No normalisation", "roi_greyworld": "Grey-world", "roi_reinhard": "Reinhard",
      "whole_image_none": "Whole image", "dinov2_vitb": "DINOv2 ViT-B"}
sp = SP[SP.arm.isin(an)].copy()
xs = np.arange(len(an)); w = .35
for j, (sub, c, lab, mk) in enumerate([("all_subjects", GREY, "All subjects", "o"),
                                       ("non_anemic_only", ACC, "Non-anaemic only", "D")]):
    v = sp[sp.subset == sub].set_index("arm").loc[list(an)]
    xj = xs + (j - .5) * .16
    ax.vlines(xj, .4, v.auroc, color=c, lw=.8, alpha=.55)
    ax.errorbar(xj, v.auroc, yerr=[v.auroc - v.auroc_lo, v.auroc_hi - v.auroc],
                fmt=mk, ms=3.8, color=c, lw=.9, capsize=1.5, label=lab)
ax.set_ylim(.4, 1.06)
ax.set_xticks(xs); ax.set_xticklabels([an[a] for a in an], rotation=25, ha="right", fontsize=5.5)
ax.set_ylabel("AUROC for predicting site"); ax.legend(frameon=False, fontsize=5.5, loc="lower left")
ax.text(.02,.30,"axis starts at 0.4", transform=ax.transAxes, fontsize=5, color=GREY)
ax.set_title("Site stays near-perfectly predictable"); panel_letter(ax, "c")
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_validation_practice.png"); plt.close(fig)
print("figures written:", sorted(os.listdir(FIG)))
