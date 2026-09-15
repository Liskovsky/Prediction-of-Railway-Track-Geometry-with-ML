"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Načte vstupní data, upraví znaménka u posunů a vypočítá relativní odchylky (Rs).
Obsahuje ochranu proti dělení nulou a ignoruje příliš malé hodnoty (šum do 3 mm).
Výsledky následně zabalí zpět do formátu Orange tabulky pro další zpracování.
"""

import pandas as pd
import numpy as np
import Orange

# ---------------------------------------------------------
# 1. Převod vstupních dat na Pandas DataFrame
# ---------------------------------------------------------
# in_data.X obsahuje samotné číselné hodnoty
# in_data.domain.attributes obsahuje názvy sloupců z předchozího widgetu
df = pd.DataFrame(
    in_data.X, 
    columns=[var.name for var in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 2. Úprava znamének
# ---------------------------------------------------------
# Otočení směru posunu (násobení -1) pro senzory/měření D1 a D2
df["UpravenyPosun_D1"] = df["FrontOffset_D1"] * -1
df["UpravenyPosun_D2"] = df["FrontOffset_D2"] * -1

# ---------------------------------------------------------
# 3. Výpočet relativní odchylky (Rs) s filtrem šumu
# ---------------------------------------------------------
# np.where funguje jako podmínka IF v Excelu: np.where(podmínka, platí, neplatí)
# Pokud je absolutní hodnota upraveného posunu menší než 3 (např. milimetry),
# považujeme to za šum a rovnou zapíšeme 0 (tím se i vyhneme chybě dělení nulou).
# Jinak vypočítáme procentuální rozdíl mezi upraveným posunem a referenčním měřením (G2/G3).

df["Rs_D1"] = np.where(
    np.abs(df["UpravenyPosun_D1"]) < 3,
    0,
    ((df["UpravenyPosun_D1"] - df["posun [mm]_G2"]) / df["UpravenyPosun_D1"]) * 100
)

df["Rs_D2"] = np.where(
    np.abs(df["UpravenyPosun_D2"]) < 3,
    0,
    ((df["UpravenyPosun_D2"] - df["posun [mm]_G3"]) / df["UpravenyPosun_D2"]) * 100
)

# ---------------------------------------------------------
# 4. Porovnání dvou stavů (rozdíl odchylek)
# ---------------------------------------------------------
# Vypočítáme celkový rozdíl mezi odchylkou D2 a D1
df["PerRs"] = df["Rs_D2"] - df["Rs_D1"]

# ---------------------------------------------------------
# 5. Zpětný převod do formátu Orange
# ---------------------------------------------------------
# Aby další widgety v Orange (např. Data Table nebo Scatter Plot) uměly
# s našimi novými daty pracovat, musíme z Pandas DataFrame vyrobit zpět objekt Orange.

# Vytvoříme novou definici sloupců (tzv. doménu) - řekneme, že všechny sloupce jsou čísla (ContinuousVariable)
attributes = [Orange.data.ContinuousVariable(name) for name in df.columns]
domain = Orange.data.Domain(attributes)

# Vytvoříme finální tabulku, kterou pošleme na výstup (out_data)
out_data = Orange.data.Table(domain, df.to_numpy())