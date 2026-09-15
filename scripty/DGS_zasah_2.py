"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Vyhodnocení nutnosti a reálného použití dynamického stabilizátoru (DGS) 
pro DRUHÉ měření / druhý podbíjecí cyklus (fáze D2). 
Aplikuje stejnou rozhodovací logiku jako u fáze D1 – kontroluje překročení zdvihu 
nad 60 mm a porovnává to s reálnými daty zátěže a frekvence stroje.
Výsledek čistí a vrací jako Orange tabulku.
"""

import pandas as pd
import numpy as np
import Orange

# ============================================
# 1) ORANGE → PANDAS (Načtení všech typů dat)
# ============================================
# Načtení číselných hodnot (X), cílových proměnných (class_vars) a metadat (metas)
# do jednotné Pandas tabulky pro snadnější manipulaci.
df = pd.DataFrame(in_data.X, columns=[v.name for v in in_data.domain.attributes])

for cv in in_data.domain.class_vars:
    df[cv.name] = in_data.get_column(cv)

for mv in in_data.domain.metas:
    df[mv.name] = in_data.get_column(mv)

# ============================================
# 2) INTERNÍ PROMĚNNÁ 
# ============================================
# Změna oproti předchozímu skriptu: Zkoumáme zdvih z měření D2!
audit_zved = df["LiftRight_D2"]

# ============================================
# 3) KONFIGURACE A DEFINICE VSTUPŮ (Fáze D2)
# ============================================
DGS_THRESHOLD_MM = 60.0  # Hranice: nad 60 mm zdvihu je stabilizace povinná

LIFT = audit_zved
# Načtení zátěže a frekvence stroje pro měření D2
LOAD = pd.to_numeric(df["VerticalLoad_D2"], errors="coerce")
FREQ = pd.to_numeric(df["DGS-Frequency_D2"], errors="coerce")

# ============================================
# 4) LOGIKA DGS (Vyhodnocení stabilizace pro D2)
# ============================================
# 1. Bylo potřeba stabilizovat?
df["DGS_need_D2"] = (LIFT > DGS_THRESHOLD_MM)
# 2. Jsou v datech stroje pro D2 dostupné záznamy?
df["DGS_known_D2"] = LOAD.notna() | FREQ.notna()
# 3. Byl stabilizátor v D2 reálně zapnutý?
df["DGS_used_D2"] = (LOAD > 0) | (FREQ > 0)

# Přiřazení výsledné známky (statusu) stavu stabilizace pro D2:
df["DGS_status_D2"] = np.select(
    [
        (~df["DGS_need_D2"] & df["DGS_known_D2"] & ~df["DGS_used_D2"]), # 0: Nebylo třeba a nepoužilo se (OK)
        (~df["DGS_need_D2"] & df["DGS_known_D2"] &  df["DGS_used_D2"]), # 1: Nebylo třeba, ale použilo se
        ( df["DGS_need_D2"] & df["DGS_known_D2"] &  df["DGS_used_D2"]), # 2: Bylo třeba a použilo se (OK)
        ( df["DGS_need_D2"] & df["DGS_known_D2"] & ~df["DGS_used_D2"]), # 3: Bylo třeba, ale NEPOUŽILO SE (Chyba!)
        ( df["DGS_need_D2"] & ~df["DGS_known_D2"])                      # 4: Bylo třeba, chybí data ze stroje
    ],
    [0, 1, 2, 3, 4],
    default=np.nan
)

# ============================================
# 5) PŘEVOD TRUE/FALSE NA ČÍSLA (1/0)
# ============================================
# Orange potřebuje pro výpočty/grafy čistá čísla místo textových boolean hodnot
bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
df[bool_cols] = df[bool_cols].astype(int)

# ============================================
# 6) ROZDĚLENÍ SLOUPCŮ (Příprava pro Orange)
# ============================================
# Separace metadat (popisky, poloha, staničení)
meta_cols = [c for c in [
    "Pos_m", "stan [km]_G1", "stan [km]_G2", 
    "stan [km]_G3", "SyncPos_D1", "SyncPos_D2"
] if c in df.columns]

# Odstranění dočasných nebo nechtěných sloupců
ignore_cols = [c for c in [
    "Selected", "Selected (1)", "ValueOfPosun", 
    "ValueOfZved", "IF_flag", "IF_score"
] if c in df.columns]

# Výběr všech zbylých numerických dat pro další analýzu
feature_cols = [
    c for c in df.columns
    if c not in meta_cols + ignore_cols
    and pd.api.types.is_numeric_dtype(df[c])
]

# ============================================
# 7) REKONSTRUKCE ORANGE TABULKY 
# ============================================
# Vytvoření definice (domény) datových typů pro Orange
attributes = [Orange.data.ContinuousVariable(c) for c in feature_cols]
metas = [Orange.data.StringVariable(c) for c in meta_cols]
domain = Orange.data.Domain(attributes, metas=metas)

# Převod dat z Pandas tabulky zpět do čistých NumPy matic
X = df[feature_cols].to_numpy(dtype=float)
M = df[meta_cols].astype(str).to_numpy() if meta_cols else None

# Odeslání tabulky do výstupu widgetu
out_data = Orange.data.Table(domain, X, metas=M)