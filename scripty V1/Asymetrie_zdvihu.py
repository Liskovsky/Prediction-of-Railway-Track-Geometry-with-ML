"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Načte vstupní data a vypočítá výškovou asymetrii (rozdíl zdvihu) mezi levou 
a pravou stranou (např. u kolejnic). Výsledek pomáhá identifikovat naklonění 
nebo nerovnoměrné sedání trati. Upravená data vrací zpět ve formátu Orange.
"""

import pandas as pd
import numpy as np
import Orange

# ---------------------------------------------------------
# 1. Převod vstupních dat na Pandas DataFrame
# ---------------------------------------------------------
# Data z předchozího widgetu (in_data) si převedeme do tabulky Pandas,
# názvy sloupců si automaticky vytáhneme z metadat Orange.
df = pd.DataFrame(
    in_data.X, 
    columns=[var.name for var in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 2. Výpočet asymetrie (příčné nerovnosti)
# ---------------------------------------------------------
# Vytvoříme nový sloupec "ZAsymetrie_D1", který vznikne jednoduchým
# odečtením pravé strany (LiftRight) od levé strany (LiftLeft).
# Kladný výsledek znamená, že je levá strana výš, záporný, že je výš pravá.
df["ZAsymetrie_D1"] = df["LiftLeft_D1"] - df["LiftRight_D1"]

# ---------------------------------------------------------
# 3. Zpětný převod do formátu Orange
# ---------------------------------------------------------
# Abychom tabulku mohli poslat dál (např. do grafu nebo pro uložení),
# musíme ji vrátit do nativního formátu Orange.

# Řekneme programu, že všechny sloupce (včetně našeho nového) jsou čísla.
attributes = [Orange.data.ContinuousVariable(name) for name in df.columns]
domain = Orange.data.Domain(attributes)

# Zabalíme čistá čísla z Pandas (df.to_numpy()) do nové Orange tabulky.
out_data = Orange.data.Table(domain, df.to_numpy())