"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: EXPLAINABLE AI (XAI) - Interpretace modelu Gradient Boosting.
Tento skript analyzuje "černou skříňku" Gradient Boosting klasifikátoru.
Na rozdíl od Random Forestu (který staví stromy paralelně), Gradient Boosting 
staví stromy sekvenčně. Skript proto analyzuje úvodní strom (který nese 
největší váhu rozhodnutí), počítá Partial Dependence Plot (PDP) a generuje 
komplexní SHAP analýzu pro pochopení vlivu jednotlivých parametrů na degradaci trati.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.backends.backend_pdf import PdfPages
import shap
from sklearn import tree
from sklearn.tree import _tree


# ============================================================
# 1) UŽIVATELSKÉ NASTAVENÍ (Konfigurace reportu)
# ============================================================
track = "K4"                     # Označení zkoumané koleje
target_feature = "AuditZved_D1"  # Parametr pro detailní analýzu vlivu (PDP)
target_unit = "mm"               # Fyzikální jednotka pro osu Y
risk_class = "0"                 # Třída představující "Závadu/Riziko"
tree_max_depth = 2               # Kolik pater stromu se má vykreslit do PDF

# Gradient Boosting specifické nastavení
num_trees_to_plot = 4            # Počet úvodních stromů, které chceme vizualizovat (uloží se na 2 strany A4)

# SHAP konfigurace pro rozumnou rychlost výpočtu
max_samples = 1000
max_display = 15
background_size = 200

output_dir = r"C:\Users\matyv\Downloads"


# ============================================================
# 2) & 3) NAČTENÍ MODELU A DAT Z ORANGE
# ============================================================
if in_object is None:
    raise ValueError("Chybí model. Připoj výstup z widgetu Gradient Boosting.")
if in_data is None:
    raise ValueError("Chybí data. Připoj datovou sadu do vstupu Data.")

gb = in_object
gb_model = gb.skl_model  # Nativní scikit-learn model uvnitř Orange obálky
data = in_data

feature_names = [attr.name for attr in data.domain.attributes]
class_names = [str(v) for v in data.domain.class_var.values]
X = pd.DataFrame(data.X, columns=feature_names)


# ============================================================
# 4) DIAGNOSTIKA MODELU A MATEMATICKÉ OŠETŘENÍ
# ============================================================
if type(gb_model).__name__ != "GradientBoostingClassifier":
    raise TypeError(f"Tento skript je určen pro Gradient Boosting. Na vstupu je: {type(gb_model).__name__}")
if len(class_names) != 2:
    raise ValueError("Skript je připraven pro binární klasifikaci.")

risk_class_idx = class_names.index(risk_class)

# DŮLEŽITÉ: Scikit-learn Gradient Boosting u binární klasifikace nevrací přímo 
# pravděpodobnosti (0-1), ale tzv. log-odds (logaritmus šance). 
# Musíme proto ošetřit znaménko podle toho, jakou třídu považujeme za riziko.
raw_sign = -1.0 if risk_class_idx == 0 else 1.0

print("=" * 60 + "\nDIAGNOSTIKA GRADIENT BOOSTING\n" + "=" * 60)
print(f"Kolej: {track} | Model: {type(gb_model).__name__} | Počet bází (stromů): {len(gb_model.estimators_)}")


# ============================================================
# 5) VÝSTUPNÍ SOUBORY
# ============================================================
os.makedirs(output_dir, exist_ok=True)
path_tree = os.path.join(output_dir, f"GB_model_stromy_{track}.pdf")
path_rule = os.path.join(output_dir, f"GB_Cesta_k_chybe_{track}.pdf")
path_pdp  = os.path.join(output_dir, f"GB_PDP_graf_{track}.pdf")
path_shap = os.path.join(output_dir, f"SHAP_Explain_GB_Model_{track}.pdf")


# ============================================================
# 6) EXTRAKCE CEST Z PRVNÍHO STROMU (Úvodní logika)
# ============================================================
# U Gradient Boostingu dává největší smysl analyzovat první strom, 
# protože ten zachycuje nejhrubší a nejdůležitější pravidla v datech.
def extract_gb_paths(model_tree):
    tree_ = model_tree.tree_
    feature_name = [feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!" for i in tree_.feature]
    paths = []

    def recurse(node, path):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            recurse(tree_.children_left[node], path + [f"{name} <= {threshold:.2f}"])
            recurse(tree_.children_right[node], path + [f"{name} > {threshold:.2f}"])
        else:
            # Hodnota v listu Gradient Boostingu představuje "posun" (příspěvek)
            val = float(tree_.value[node][0, 0])
            samples = int(tree_.n_node_samples[node])
            risk_score = val * raw_sign

            paths.append({
                "conditions": list(path), "samples": samples,
                "raw_value": val, "risk_contribution": risk_score
            })

    recurse(0, [])
    return paths

# Extrakce pravidla s největším příspěvkem k riziku závady
first_tree = gb_model.estimators_[0, 0]
gb_paths = extract_gb_paths(first_tree)
gb_paths.sort(key=lambda x: (x["risk_contribution"], x["samples"]), reverse=True)

top_path = gb_paths[0]
top_rule_conditions, top_samples, top_risk_contrib = top_path["conditions"], top_path["samples"], top_path["risk_contribution"]


# ============================================================
# 7) PDF – VIZUALIZACE STROMŮ (Vícestránkové PDF)
# ============================================================
# Tvorba reportu s ukázkou toho, jak model postupně (sekvenčně) zpřesňuje své odhady.
with PdfPages(path_tree) as pdf:
    for page_start in range(0, num_trees_to_plot, 2):
        fig_trees, axes = plt.subplots(nrows=2, ncols=1, figsize=(8.27, 11.69), dpi=300) # Formát A4

        for row_idx in range(2):
            tree_idx = page_start + row_idx
            ax = axes[row_idx]

            if tree_idx < len(gb_model.estimators_):
                t_estimator = gb_model.estimators_[tree_idx, 0]
                tree.plot_tree(
                    t_estimator, feature_names=feature_names, max_depth=tree_max_depth,
                    impurity=False, filled=True, rounded=True, fontsize=8, precision=2, ax=ax, node_ids=False
                )
                ax.set_title(f"Gradient Boosting – Sekvenční strom {tree_idx + 1} | Kolej {track}", fontsize=10, fontweight="bold", pad=10)
            else:
                ax.axis("off")

        plt.tight_layout(pad=2.0, h_pad=3.0)
        pdf.savefig(fig_trees, bbox_inches="tight")
        plt.close(fig_trees)


# ============================================================
# 8) PDF – DOMINANTNÍ VĚTEV MODELU (Textový výstup pro inženýry)
# ============================================================
rule_text = "POČÁTEČNÍ KRITICKÁ VĚTEV GRADIENT BOOSTINGU:\n" + "─" * 54 + "\n\n"
for i, condition in enumerate(top_rule_conditions):
    rule_text += f"  Krok {i + 1}:  {condition}\n"

rule_text += "\n" + "─" * 54 + "\n"
rule_text += f"  Zdroj: Úvodní báze modelu (Strom 1)\n  Počet zasažených vzorků: {top_samples}\n"
rule_text += f"  Příspěvek k rizikovému skóre: {top_risk_contrib:+.2f}\n\n"
rule_text += f"  ➔ VÝSLEDEK: Větev s nejvyšším počátečním posunem\n              směrem k degradaci koleje (Třída {risk_class})"

fig_rule, ax_rule = plt.subplots(figsize=(8.5, max(5.0, 3.5 + len(top_rule_conditions) * 0.35)), dpi=300)
ax_rule.axis("off")
fig_rule.text(
    0.5, 0.5, rule_text, ha="center", va="center", fontsize=11, fontfamily="sans-serif",
    bbox=dict(boxstyle="square,pad=1.5", facecolor="#f8f9fa", edgecolor="#343a40", alpha=0.9, linewidth=1.2)
)
fig_rule.savefig(path_rule, format="pdf", bbox_inches="tight")
plt.close(fig_rule)


# ============================================================
# 9) & 10) VÝPOČET A VYKRESLENÍ PDP (Izolovaný vliv parametru)
# ============================================================
feature_values = X[target_feature].dropna()
x_min, x_max = np.percentile(feature_values, 5), np.percentile(feature_values, 95)
grid = np.linspace(x_min, x_max, 100)
pdp_probability = []

for value in grid:
    X_temp = X.copy()
    X_temp[target_feature] = value
    pdp_probability.append(np.mean(gb_model.predict_proba(X_temp)[:, risk_class_idx]))

fig_pdp, ax_pdp = plt.subplots(figsize=(9, 5), dpi=300)
ax_pdp.plot(grid, pdp_probability, linewidth=3, color="#2980b9")
ax_pdp.set_title(f"Detailní vliv parametru {target_feature} – GB, Kolej {track}", pad=15, fontweight="bold")
ax_pdp.set_xlabel(f"Naměřená hodnota parametru: {target_feature} [{target_unit}]")
ax_pdp.set_ylabel(f"Pravděpodobnost závady (třída {risk_class})")
ax_pdp.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
ax_pdp.set_ylim(0, 1)
ax_pdp.grid(True, linestyle="--", alpha=0.5)
fig_pdp.tight_layout()
fig_pdp.savefig(path_pdp, format="pdf", bbox_inches="tight")
plt.close(fig_pdp)


# ============================================================
# 11) - 14) SHAP ANALÝZA PRO GRADIENT BOOSTING
# ============================================================
X_explain = X.sample(n=max_samples, random_state=42) if len(X) > max_samples else X.copy()
X_background = X.sample(n=background_size, random_state=123) if len(X) > background_size else X.copy()

explainer = shap.TreeExplainer(gb_model, data=X_background, feature_perturbation="interventional", model_output="probability")
shap_result = explainer(X_explain, check_additivity=False)
values = np.asarray(shap_result.values)

# Ošetření formátu matice SHAP hodnot
if values.ndim == 3:
    shap_values_target = values[:, :, risk_class_idx]
elif values.ndim == 2:
    shap_values_target = values.copy()
    if risk_class_idx == 0:
        shap_values_target = -shap_values_target

plt.figure(figsize=(11.5, 7.5))
shap.summary_plot(shap_values_target, X_explain, feature_names=feature_names, plot_type="dot", max_display=max_display, show=False)

fig_shap = plt.gcf()
fig_shap.set_size_inches(11.5, 7.5)
ax_shap = fig_shap.axes[0]

ax_shap.set_title(f"Vliv parametrů na predikci degradace koleje u GB modelu – Kolej {track}", fontsize=15, fontweight="bold", pad=18)
ax_shap.set_xlabel(f"Vliv na výstup modelu pro třídu {risk_class} (SHAP hodnota)", fontsize=12, labelpad=10)
ax_shap.axvline(x=0, linewidth=0.8, alpha=0.7)
ax_shap.grid(axis="y", linestyle=":", alpha=0.20)

if len(fig_shap.axes) > 1:
    colorbar_ax = fig_shap.axes[-1]
    colorbar_ax.set_ylabel("Hodnota parametru v datech", fontsize=11, labelpad=8)
    ticks = colorbar_ax.get_yticks()
    if len(ticks) >= 2:
        colorbar_ax.set_yticks([ticks[0], ticks[-1]])
        colorbar_ax.set_yticklabels(["Nízká", "Vysoká"])

fig_shap.tight_layout()
fig_shap.savefig(path_shap, format="pdf", bbox_inches="tight")
plt.close(fig_shap)


# ============================================================
# 15) & 16) ZÁVĚR A PROPŮŠTĚNÍ DAT
# ============================================================
print("\n" + "=" * 60 + "\nGB DIAGNOSTIKA DOKONČENA\n" + "=" * 60)
out_data = in_data
out_object = in_object