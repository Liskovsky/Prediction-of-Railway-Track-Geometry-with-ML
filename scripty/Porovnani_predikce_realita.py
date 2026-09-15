"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Mezikolejová validace modelů (Cross-Track Validation).
Skript testuje schopnost generalizace (zobecnění) umělé inteligence. 
Aplikuje modely natrénované na jedné koleji (např. K1) na zcela nová, 
neviděná data z jiné koleje (např. K4). 
Generuje komplexní reportovací graf: nahoře vizualizuje reálnou geometrii trati, 
dole porovnává predikce AI se skutečným stavem a automaticky počítá přesnost (Accuracy).
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================================
# 1) PARAMETRY TESTOVÁNÍ (Konfigurace experimentu)
# ============================================================
# Zde určujeme, jaký "mozek" (natrénovaný model) testujeme na jakém těle (nová data)
train_track = "K1"      # Kolej, na které se model učil historické závislosti
test_track  = "K4"      # Kolej, na kterou model právě teď aplikujeme naslepo

output_dir = r"C:\Users\matyv\Downloads"
km_col = "stan [km]_G4" # Sloupec určující absolutní staničení trati

# ============================================================
# 2) DYNAMICKÉ NASTAVENÍ DLE KOLEJÍ
# ============================================================
# Automatické generování názvu výstupního reportu
save_pdf_path = os.path.join(
    output_dir, 
    f"Mezikolejova_validace_{train_track}_na_{test_track}.pdf"
)

# Seznam možných názvů modelů, které budeme v datech hledat
expected_model_names = [
    f"Random Forest {train_track}",
    f"Gradient Boosting {train_track}",
    f"Grad. Boost. {train_track}",
    f"Tree {train_track}"
]

# ============================================================
# 3) NAČTENÍ A PŘÍPRAVA DAT
# ============================================================
# Převod dat z Orange do Pandas a sloučení všech atributů a metadat
df = pd.DataFrame(in_data.X, columns=[v.name for v in in_data.domain.attributes])

for m in in_data.domain.metas:
    df[m.name] = in_data.get_column(m)

for c in in_data.domain.class_vars:
    df[c.name] = in_data.get_column(c)

# Zabezpečení: Pokud se staničení jmenuje trochu jinak, skript si ho najde
if km_col not in df.columns:
    possible_km = [c for c in df.columns if "stan" in c.lower() or "pos_m" in c.lower()]
    km_col = possible_km[0] if possible_km else df.columns[0]

# Vyčištění dat - odstranění prázdných řádků a seřazení podle kilometrů
df[km_col] = pd.to_numeric(df[km_col], errors="coerce")
df = df.dropna(subset=[km_col]).sort_values(km_col).reset_index(drop=True)
x = df[km_col]

# Automatické dohledání sloupců s predikcemi od konkrétních modelů
found_models = [m for m in expected_model_names if m in df.columns]

# Fallback: Pokud modely neměly přesný název z expected_model_names,
# hledáme je v metadatech podle toho, zda obsahují název trénovací koleje
if not found_models:
    found_models = [
        v.name for v in in_data.domain.metas 
        if v.is_discrete 
        and train_track in v.name 
        and not any(ign in v.name for ign in ["Selected", "IF_", "Y_OK"])
    ]

# Nouzový fallback: Jakékoliv predikce v metadatech
if not found_models:
    found_models = [
        v.name for v in in_data.domain.metas 
        if v.is_discrete 
        and not any(ign in v.name for ign in ["Selected", "IF_", "Y_OK"])
    ]

print(f"Mezikolejová validace: Trénováno na {train_track} -> Testováno na {test_track}")
print(f"Nalezené predikční sloupce: {found_models}")

# ============================================================
# 4) VYKRESLENÍ GRAFU (Report pro inženýry a management)
# ============================================================
# Vytvoření plátna se dvěma grafy pod sebou. 
# Horní zabírá více místa (ratio 2:1.3) a sdílí osu X (staničení).
fig, (ax1, ax2) = plt.subplots(
    2, 1, sharex=True, figsize=(14, 8.5), dpi=300,
    gridspec_kw={'height_ratios': [2, 1.3]}
)

# --- HORNÍ GRAF: FYZICKÁ GEOMETRIE V G4 ---
# Vykresluje reálný finální stav trati, který se model snažil předpovědět.
if "zdvih [mm]_G4" in df.columns:
    ax1.plot(x, df['zdvih [mm]_G4'], label=f'Zdvih G4 ({test_track})', color='#1f77b4', linewidth=1.5)
if "posun [mm]_G4" in df.columns:
    ax1.plot(x, df['posun [mm]_G4'], label=f'Posun G4 ({test_track})', color='#d62728', linewidth=1.5)

# Vykreslení tolerančních pásem (normy)
ax1.axhline(5.0,  color='#1f77b4', linestyle='--', alpha=0.5, label='Tolerance Zdvih (±5 mm)')
ax1.axhline(-5.0, color='#1f77b4', linestyle='--', alpha=0.5)
ax1.axhline(10.0,  color='#d62728', linestyle='-.', alpha=0.5, label='Tolerance Posun (±10 mm)')
ax1.axhline(-10.0, color='#d62728', linestyle='-.', alpha=0.5)

ax1.set_title(
    f'Mezikolejová validace: Měřená geometrie G4 ({test_track}) vs. Predikce modelů trénovaných na {train_track}', 
    fontsize=14, fontweight='bold', pad=12
)
ax1.set_ylabel('Odchylka [mm]', fontsize=13, fontweight='bold')

# Zvýraznění os a přidání legendy
ax1.tick_params(axis='both', labelsize=12)
for label in ax1.get_yticklabels():
    label.set_fontweight('bold')

ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='upper right', framealpha=0.9, ncol=2, fontsize=9.5)


# --- SPODNÍ GRAF: ČISTÉ SCHODOVÉ PREDIKCE (Logika a AI) ---
# Vizualizuje, kdy si model myslí, že je trať OK, a kdy predikuje VADU.
colors = ['#2ca02c', '#9467bd', '#ff7f0e', '#17becf']
y_ticks, y_labels = [], []

# 1. Vykreslení Ground Truth (Skutečnosti dle norem)
has_gt = "Y_OK" in df.columns
if has_gt:
    # Převrácení logiky pro lepší čtení grafu (0 = OK (dole), 1 = Vada (nahoře))
    y_gt = np.where(pd.to_numeric(df["Y_OK"], errors="coerce") == 0, 1.0, 0.0)
    offset_gt = 0.0
    
    # Step graf (schodovitý graf) ideální pro binární stavy
    ax2.step(x, y_gt + offset_gt, where='mid', label=f"Skutečnost G4 ({test_track})", linewidth=2.0, color='#34495e')
    ax2.text(x.iloc[0], offset_gt + 1.15, f' Skutečnost G4 ({test_track}) – Referenční stav', fontweight='bold', fontsize=10, color='#34495e')
    y_ticks.extend([offset_gt, offset_gt + 1.0])
    y_labels.extend(['OK', 'VADA'])

# 2. Vykreslení jednotlivých modelů a srovnání se skutečností
for idx, m_name in enumerate(found_models):
    y_raw = pd.to_numeric(df[m_name], errors="coerce")
    y_bin = np.where(y_raw == 0, 1.0, 0.0)
    
    # Vertikální odsazení křivek, aby se nepřekrývaly a byly čitelné
    offset = (idx + (1 if has_gt else 0)) * 1.6
    col = colors[idx % len(colors)]
    
    # Zásadní metrika: Procentuální shoda modelu s realitou (Accuracy)
    acc_text = ""
    if has_gt:
        accuracy = np.mean(y_bin == y_gt) * 100.0
        acc_text = f" | Shoda s G4: {accuracy:.1f} %"

    ax2.step(x, y_bin + offset, where='mid', label=m_name, linewidth=2.0, color=col)
    ax2.text(x.iloc[0], offset + 1.15, f" {m_name}{acc_text}", fontweight='bold', fontsize=10, color=col)
    
    y_ticks.extend([offset, offset + 1.0])
    y_labels.extend(['OK', 'VADA'])

# Formátování spodního grafu
ax2.set_yticks(y_ticks)
ax2.set_yticklabels(y_labels, fontsize=10, fontweight='bold')
ax2.tick_params(axis='x', labelsize=12)
for label in ax2.get_xticklabels():
    label.set_fontweight('bold')

ax2.set_xlabel('Kilometrická poloha [km]', fontsize=13, fontweight='bold', labelpad=9)
ax2.set_ylabel('Stav úseku', fontsize=13, fontweight='bold')

total_levels = len(found_models) + (1 if has_gt else 0)
ax2.set_ylim(-0.3, total_levels * 1.6 + 0.3)
ax2.grid(True, axis='x', linestyle='--', alpha=0.4)

plt.tight_layout()

# ============================================================
# 5) ULOŽENÍ A ZOBRAZENÍ
# ============================================================
os.makedirs(output_dir, exist_ok=True)
fig.savefig(save_pdf_path, format='pdf', bbox_inches='tight')
plt.show()

print(f"Výsledný graf byl úspěšně uložen do:\n{save_pdf_path}")