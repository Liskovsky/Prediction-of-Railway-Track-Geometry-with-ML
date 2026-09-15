"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Vyhodnocení nutnosti a reálného použití dynamického stabilizátoru (DGS).
Skript zkontroluje, zda zdvih koleje překročil kritickou mez (60 mm), ověří 
dostupnost dat o zátěži/frekvenci a vyhodnotí, zda byl stabilizátor správně použit.
Následně data vyčistí, rozdělí na číselné hodnoty a metadata a vrátí do Orange.
"""

import pandas as pd
import numpy as np
import Orange

# ============================================
# 1) ORANGE → PANDAS (Rozšířené načítání)
# ============================================
# Oproti jednodušším skriptům zde nenačítáme jen číselná data (X), 
# ale i cílové proměnné (class_vars) a textové popisky/metadata (metas).
df = pd.DataFrame(in_data.X, columns=[v.name for v in in_data.domain.attributes])

for cv in in_data.domain.class_vars:
    df[cv.name] = in_data.get_column(cv)

for mv in in_data.domain.metas:
    df[mv.name] = in_data.get_column(mv)

# ============================================
# 2) INTERNÍ PROMĚNNÁ 
# ============================================
# Pro lepší čitelnost si uložíme zkoumaný zdvih pravého pásu do proměnné
audit_zved = df["LiftRight_D1"]

# ============================================
# 3) KONFIGURACE A DEFINICE VSTUPŮ
# ============================================
DGS_THRESHOLD_MM = 60.0  # Hranice: nad 60 mm zdvihu je stabilizace povinná

LIFT = audit_zved
# Načtení dat ze stroje (zátěž a frekvence). errors="coerce" zajistí, 
# že pokud je v datech chyba/text, převede se na NaN (neznámá hodnota).
LOAD = pd.to_numeric(df["VerticalLoad_D1"], errors="coerce")
FREQ = pd.to_numeric(df["DGS-Frequency_D1"], errors="coerce")

# ============================================
# 4) LOGIKA DGS (Vyhodnocení stabilizace)
# ============================================
# Vytvoříme 3 pomocné "přepínače" (True/False):
# 1. Bylo potřeba stabilizovat? (Zdvih > 60 mm)
df["DGS_need_D1"] = (LIFT > DGS_THRESHOLD_MM)
# 2. Máme ze stroje vůbec nějaká data? (Zátěž nebo frekvence nejsou prázdné)
df["DGS_known_D1"] = LOAD.notna() | FREQ.notna()
# 3. Běžel stabilizátor? (Hodnoty zátěže nebo frekvence jsou větší než 0)
df["DGS_used_D1"] = (LOAD > 0) | (FREQ > 0)

# Pomocí np.select (funguje jako hromadné IF-ELSE) přiřadíme stavový kód 0 až 4:
df["DGS_status_D1"] = np.select(
    [
        (~df["DGS_need_D1"] & df["DGS_known_D1"] & ~df["DGS_used_D1"]), # 0: Nebylo třeba a nepoužilo se (V pořádku)
        (~df["DGS_need_D1"] & df["DGS_known_D1"] &  df["DGS_used_D1"]), # 1: Nebylo třeba, ale použilo se (Práce navíc)
        ( df["DGS_need_D1"] & df["DGS_known_D1"] &  df["DGS_used_D1"]), # 2: Bylo třeba a použilo se (Správný zásah)
        ( df["DGS_need_D1"] & df["DGS_known_D1"] & ~df["DGS_used_D1"]), # 3: Bylo třeba, ale NEPOUŽILO SE (Chyba/Riziko!)
        ( df["DGS_need_D1"] & ~df["DGS_known_D1"])                      # 4: Bylo třeba, ale chybí data ze stroje
    ],
    [0, 1, 2, 3, 4],  # Výsledné kódy pro výše uvedené podmínky
    default=np.nan    # Zbytek případů (nemělo by nastat)
)

# ============================================
# 5) PŘEVOD TRUE/FALSE NA ČÍSLA (1/0)
# ============================================
# Orange a strojové učení lépe pracují s čísly (1/0) než s textem True/False.
bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
df[bool_cols] = df[bool_cols].astype(int)

# ============================================
# 6) ROZDĚLENÍ SLOUPCŮ (Příprava pro Orange)
# ============================================
# Vyčleníme sloupce, které slouží jen pro orientaci (metadata = poloha, staničení)
meta_cols = [c for c in [
    "Pos_m", "stan [km]_G1", "stan [km]_G2", 
    "stan [km]_G3", "SyncPos_D1", "SyncPos_D2"
] if c in df.columns]

# Vyčleníme sloupce, které pro další analýzu nechceme (pomocné vlajky, selekce)
ignore_cols = [c for c in [
    "Selected", "Selected (1)", "ValueOfPosun", 
    "ValueOfZved", "IF_flag", "IF_score"
] if c in df.columns]

# Zbytek číselných sloupců budou naše hlavní data (features)
feature_cols = [
    c for c in df.columns
    if c not in meta_cols + ignore_cols
    and pd.api.types.is_numeric_dtype(df[c])
]

# ============================================
# 7) REKONSTRUKCE ORANGE TABULKY 
# ============================================
# Nastavíme datové typy pro Orange (Continuous pro čísla, String pro metadata)
attributes = [Orange.data.ContinuousVariable(c) for c in feature_cols]
metas = [Orange.data.StringVariable(c) for c in meta_cols]

# Vytvoření definice tabulky (bez cílové proměnné - targetu)
domain = Orange.data.Domain(attributes, metas=metas)

# Extrakce samotných hodnot z Pandas zpět do NumPy polí
X = df[feature_cols].to_numpy(dtype=float)
M = df[meta_cols].astype(str).to_numpy() if meta_cols else None

# Složení finální tabulky a odeslání ven z widgetu
out_data = Orange.data.Table(domain, X, metas=M)