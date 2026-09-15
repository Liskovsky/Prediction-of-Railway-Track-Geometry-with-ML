"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Výpočet vývoje zborcení (Twist) mezi dvěma obdobími nebo měřeními (D1 a D2).
Využívá absolutní hodnoty pro bezpečné určení, zda se stav geometrie zhoršil (nárůst vady) 
nebo zlepšil (zmenšení vady), a to nezávisle na směru samotného zborcení.
"""

import pandas as pd
import numpy as np
import Orange

# ---------------------------------------------------------
# 1. Převod vstupních dat na Pandas DataFrame
# ---------------------------------------------------------
# Převedení dat z formátu Orange (matice čísel v in_data.X)
# do pohodlné tabulky Pandas. Názvy sloupců bereme z metadat.
df = pd.DataFrame(
    in_data.X, 
    columns=[var.name for var in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 2. Výpočet změny zborcení (Rozdíl absolutních hodnot)
# ---------------------------------------------------------
# Zborcení (Twist) může být levostranné (-) i pravostranné (+). 
# Nás ale zajímá velikost (závažnost) vady. Proto nejprve obě hodnoty
# převedeme na absolutní (kladná čísla) pomocí np.abs().
# 
# Logika: 
# Kladný výsledek (+) znamená ZHORŠENÍ (vada se zvětšila).
# Záporný výsledek (-) znamená ZLEPŠENÍ (vada se zmenšila, např. po opravě).
df["RTwist"] = np.abs(df["Twist_D2"]) - np.abs(df["Twist_D1"])

# ---------------------------------------------------------
# 3. Zpětný převod do formátu Orange
# ---------------------------------------------------------
# Abychom výsledek mohli zobrazit nebo dál zpracovávat v Orange,
# musíme aktualizovanou tabulku vrátit zpět do jeho nativního formátu.

# Vytvoření domény (definice sloupců jako spojitých čísel)
attributes = [Orange.data.ContinuousVariable(name) for name in df.columns]
domain = Orange.data.Domain(attributes)

# Odeslání tabulky na výstup widgetu
out_data = Orange.data.Table(domain, df.to_numpy())