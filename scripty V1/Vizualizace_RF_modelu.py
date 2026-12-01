"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: EXPLAINABLE AI (XAI) - Interpretace a vizualizace modelu Random Forest.
Tento pokročilý skript "otevírá černou skříňku" prediktivního modelu. 
Nejenže vyhodnocuje vliv jednotlivých parametrů na degradaci koleje pomocí 
SHAP hodnot a PDP (Partial Dependence Plot), ale také algoritmicky prochází 
všechny stromy v lese, aby nalezl a vizualizoval "dominantní rizikovou cestu" 
– tedy nejčastější logické pravidlo, které vede ke vzniku závady na trati.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import shap
from sklearn import tree
from sklearn.tree import _tree

# ============================================================
# 1) UŽIVATELSKÉ NASTAVENÍ (Konfigurace reportu)
# ============================================================
track = "K4"                     # Označení koleje (pro názvy exportovaných souborů)
target_feature = "AuditZved_D1"  # Parametr, jehož izolovaný vliv chceme zkoumat v PDP
target_unit = "mm"               # Fyzikální jednotka pro osu grafu
risk_class = "0"                 # Třída představující "Závadu/Riziko" (0 = Nevyhovuje)
tree_max_depth = 2               # Hloubka vykreslovaného rozhodovacího stromu

# SHAP konfigurace (Omezení počtu vzorků pro rychlost výpočtu)
max_samples = 1000               # Počet vzorků pro vysvětlení modelu
max_display = 15                 # Kolik nejdůležitějších parametrů zobrazit v SHAP grafu
background_size = 200            # Velikost referenčního datasetu pro SHAP

output_dir = r"C:\Users\matyv\Downloads"

# ============================================================
# 2) KONTROLA VSTUPŮ Z ORANGE
# ============================================================
# Skript vyžaduje napojení na natrénovaný model a původní data.
if in_object is None:
    raise ValueError("Chybí model. Připoj výstup z widgetu Random Forest do vstupu Object.")

if in_data is None:
    raise ValueError("Chybí data. Připoj datovou sadu do vstupu Data.")

# ============================================================
# 3) NAČTENÍ MODELU A DAT (Převod do scikit-learn a Pandas)
# ============================================================
rf = in_object
rf_model = rf.skl_model  # Vytažení nativního scikit-learn modelu z obálky Orange
data = in_data

feature_names = [attr.name for attr in data.domain.attributes]
class_names = [str(v) for v in data.domain.class_var.values]
X = pd.DataFrame(data.X, columns=feature_names)

# ============================================================
# 4) DIAGNOSTIKA MODELU
# ============================================================
# Zajištění, že uživatel omylem nepřipojil jiný typ algoritmu.
if type(rf_model).__name__ != "RandomForestClassifier":
    raise TypeError(f"Tento skript je určen pro Random Forest. Na vstupu je: {type(rf_model).__name__}")
if len(class_names) != 2:
    raise ValueError("Skript je připraven pouze pro binární klasifikaci (např. OK / NOK).")
if risk_class not in class_names:
    raise ValueError(f"Třída '{risk_class}' nebyla nalezena. Dostupné třídy: {class_names}")

risk_class_idx = class_names.index(risk_class)

print("=" * 60)
print("DIAGNOSTIKA RANDOM FOREST")
print("=" * 60)
print(f"Kolej: {track} | Počet stromů: {len(rf_model.estimators_)} | Počet vzorků: {len(X)}")
print(f"PDP parametr: {target_feature} | Riziková třída: {risk_class}")

# ============================================================
# 5) VÝSTUPNÍ SOUBORY (Příprava cest pro vektorová PDF)
# ============================================================
os.makedirs(output_dir, exist_ok=True)
path_tree = os.path.join(output_dir, f"RF_model_strom_{track}.pdf")
path_rule = os.path.join(output_dir, f"RF_Cesta_k_chybe_{track}.pdf")
path_pdp  = os.path.join(output_dir, f"RF_PDP_graf_{track}.pdf")
path_shap = os.path.join(output_dir, f"SHAP_Explain_RF_Model_{track}.pdf")

# ============================================================
# 6) EXTRAKCE CEST ZE STROMU (Rozborka "Černé skříňky")
# ============================================================
def extract_paths(model_tree, tree_idx):
    """
    Rekurzivní funkce, která projde rozhodovací strom uzlík po uzlíku 
    a posbírá všechna logická pravidla (např. if Zdvih > 5 and Twist < 2), 
    která vedou k finálnímu rozhodnutí (listu).
    """
    tree_ = model_tree.tree_
    feature_name = [feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!" for i in tree_.feature]
    paths = []

    def recurse(node, path):
        # Pokud jsme ve vnitřním uzlu (rozhodování)...
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]

            # Jdeme doleva (splněná podmínka)
            left_path = list(path)
            left_path.append(f"{name} <= {threshold:.1f}")
            recurse(tree_.children_left[node], left_path)

            # Jdeme doprava (nesplněná podmínka)
            right_path = list(path)
            right_path.append(f"{name} > {threshold:.1f}")
            recurse(tree_.children_right[node], right_path)

        # Pokud jsme dorazili na konec (list - výsledek)...
        else:
            values = np.asarray(tree_.value[node][0], dtype=float)
            samples = int(tree_.n_node_samples[node])
            total = np.sum(values)
            if total <= 0: return

            probabilities = values / total
            predicted_class_idx = int(np.argmax(probabilities))
            risk_share = float(probabilities[risk_class_idx])

            paths.append({
                "conditions": list(path), "samples": samples,
                "probabilities": probabilities, "predicted_class_idx": predicted_class_idx,
                "risk_share": risk_share, "tree_idx": tree_idx, "tree_number": tree_idx + 1
            })

    recurse(0, [])
    return paths

# ============================================================
# 7) & 8) NALEZENÍ DOMINANTNÍ RIZIKOVÉ CESTY
# ============================================================
# Z tisíců pravidel ve stovkách stromů najdeme to jedno pravidlo, 
# které nejčastěji a nejspolehlivěji predikuje vznik závady.
risk_paths = []
for tree_idx, model_tree in enumerate(rf_model.estimators_):
    tree_paths = extract_paths(model_tree, tree_idx)
    for p in tree_paths:
        if p["predicted_class_idx"] == risk_class_idx:
            risk_paths.append(p)

if not risk_paths:
    raise RuntimeError("Model nenašel žádnou cestu vedoucí k závadě.")

# Seřazení podle počtu ovlivněných vzorků (nejdůležitější pravidlo) a čistoty
risk_paths.sort(key=lambda x: (x["samples"], x["risk_share"]), reverse=True)
top_path = risk_paths[0]
top_rule_conditions = top_path["conditions"]
top_samples, top_tree_idx, top_tree_number, top_risk_share = top_path["samples"], top_path["tree_idx"], top_path["tree_number"], top_path["risk_share"]

# Výběr stromu, který toto dominantní pravidlo obsahuje, pro vizualizaci
representative_tree = rf_model.estimators_[top_tree_idx]

# ============================================================
# 9) PDF – VIZUALIZACE REPREZENTATIVNÍHO STROMU
# ============================================================
# Vykreslení stromu pomocí scikit-learn (vizuální mapa rozhodování AI)
fig_tree, ax_tree = plt.subplots(figsize=(8.5, 4.5), dpi=300)
tree.plot_tree(
    representative_tree, feature_names=feature_names, class_names=class_names,
    max_depth=tree_max_depth, impurity=False, filled=True, rounded=True,
    fontsize=8, precision=1, proportion=False, ax=ax_tree
)
ax_tree.set_title(f"Rozhodovací logika RF – strom {top_tree_number} | Kolej {track}", fontsize=10, fontweight="bold", pad=12)
fig_tree.tight_layout(rect=[0, 0.05, 1, 0.95])
fig_tree.savefig(path_tree, format="pdf", bbox_inches="tight")
plt.close(fig_tree)

# ============================================================
# 10) PDF – TEXTOVÝ VÝPIS DOMINANTNÍ CESTY (Pro inženýry)
# ============================================================
# Překlad matematického pravidla do lidštiny ("Krok 1, Krok 2...")
rule_text = "DOMINANTNÍ CESTA PODPORUJÍCÍ VZNIK ZÁVADY:\n" + "─" * 52 + "\n\n"
for i, condition in enumerate(top_rule_conditions):
    rule_text += f"  Krok {i + 1}:  {condition}\n"
rule_text += "\n" + "─" * 52 + "\n"
rule_text += f"  Strom Random Forestu: {top_tree_number}\n  Počet zasažených vzorků: {top_samples}\n"
rule_text += f"  Jistota stromu u tohoto pravidla: {top_risk_share:.1%}\n\n"
rule_text += f"  ➔ VÝSLEDEK: Závada trati (Třída {risk_class})"

fig_rule, ax_rule = plt.subplots(figsize=(8.5, max(5.0, 3.5 + len(top_rule_conditions) * 0.35)), dpi=300)
ax_rule.axis("off")
fig_rule.text(
    0.5, 0.5, rule_text, ha="center", va="center", fontsize=11, fontfamily="sans-serif",
    bbox=dict(boxstyle="square,pad=1.5", facecolor="#f8f9fa", edgecolor="#343a40", alpha=0.9, linewidth=1.2)
)
fig_rule.savefig(path_rule, format="pdf", bbox_inches="tight")
plt.close(fig_rule)

# ============================================================
# 11) & 12) VÝPOČET A VYKRESLENÍ PDP (Partial Dependence Plot)
# ============================================================
# Jaký je izolovaný vliv JEDNOHO parametru (např. velikosti zdvihu) na riziko závady?
feature_values = X[target_feature].dropna()
x_min, x_max = np.percentile(feature_values, 5), np.percentile(feature_values, 95) # Odříznutí extrémů
grid = np.linspace(x_min, x_max, 100)
pdp_probability = []

# Pro každý bod na síti model znovu nasimuluje predikci
for value in grid:
    X_temp = X.copy()
    X_temp[target_feature] = value
    risk_probabilities = rf_model.predict_proba(X_temp)[:, risk_class_idx]
    pdp_probability.append(np.mean(risk_probabilities))

fig_pdp, ax_pdp = plt.subplots(figsize=(9, 5), dpi=300)
ax_pdp.plot(grid, pdp_probability, linewidth=3)
ax_pdp.set_title(f"Izolovaný vliv parametru {target_feature} na vznik závady (PDP)", pad=15, fontweight="bold")
ax_pdp.set_xlabel(f"Nasimulovaná hodnota parametru: {target_feature} [{target_unit}]")
ax_pdp.set_ylabel(f"Pravděpodobnost závady (třída {risk_class})")
ax_pdp.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
ax_pdp.set_ylim(0, 1)
ax_pdp.grid(True, linestyle="--", alpha=0.5)
fig_pdp.tight_layout()
fig_pdp.savefig(path_pdp, format="pdf", bbox_inches="tight")
plt.close(fig_pdp)

# ============================================================
# 13) & 14) VÝPOČET SHAP HODNOT (Nejmodernější interpretace AI)
# ============================================================
# Příprava dat (náhodný výběr vzorků pro urychlení náročného SHAP výpočtu)
X_explain = X.sample(n=max_samples, random_state=42) if len(X) > max_samples else X.copy()
X_background = X.sample(n=background_size, random_state=123) if len(X) > background_size else X.copy()

# TreeExplainer odhalí, jak každý parametr přispěl k celkovému rozhodnutí modelu
explainer = shap.TreeExplainer(rf_model, data=X_background, feature_perturbation="interventional", model_output="probability")
shap_result = explainer(X_explain, check_additivity=False)
values = np.asarray(shap_result.values)

# Ošetření různých verzí SHAP výstupů (3D matice vs 2D matice)
if values.ndim == 3:
    shap_values_target = values[:, :, risk_class_idx]
elif values.ndim == 2:
    shap_values_target = -values.copy() if risk_class_idx == 0 else values.copy()

# ============================================================
# 15) GLOBÁLNÍ DŮLEŽITOST DLE SHAP
# ============================================================
mean_abs_shap = np.mean(np.abs(shap_values_target), axis=0)
importance = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False)
print(f"\nTOP {max_display} nejdůležitějších příznaků (Feature Importance dle SHAP):\n")
print(importance.head(max_display).to_string(index=False))

# ============================================================
# 16) & 17) PDF – SHAP BEESWARM GRAF (Včetně české lokalizace)
# ============================================================
plt.figure(figsize=(11.5, 7.5))
shap.summary_plot(shap_values_target, X_explain, feature_names=feature_names, plot_type="dot", max_display=max_display, show=False)

fig_shap = plt.gcf()
fig_shap.set_size_inches(11.5, 7.5)
ax_shap = fig_shap.axes[0]

# Česká úprava grafu
ax_shap.set_title(f"SHAP: Vliv parametrů na predikci degradace koleje ({track})", fontsize=15, fontweight="bold", pad=18)
ax_shap.set_xlabel(f"Vliv na predikci (Šipka doprava = Zvyšuje riziko závady)", fontsize=12, labelpad=10)
ax_shap.axvline(x=0, linewidth=0.8, alpha=0.7)

# Překlad barevné legendy (červená/modrá tečka -> Vysoká/Nízká hodnota)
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
# 18) & 19) ZÁVĚR A PROPŮŠTĚNÍ DO ORANGE
# ============================================================
print("\n" + "=" * 60 + "\nRF EXPLAINABILITY DOKONČENA\n" + "=" * 60)
print(f"Všechny reporty (Strom, Pravidlo, PDP, SHAP) byly úspěšně vygenerovány do: {output_dir}")

# Posíláme data i model nezměněné dále do ekosystému Orange
out_data = in_data
out_object = in_object