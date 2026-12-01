"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Zpracovává data o zdvihu (vertikální poloze). Počítá absolutní rozdíly (tzv. audit zdvihu)
mezi referenčními a naměřenými hodnotami. Následně počítá relativní odchylky (Rz), 
přičemž aplikuje filtr na drobný šum (hodnoty pod 3 mm ignoruje).
Výsledek vrací zpět ve formátu Orange tabulky.
"""

import pandas as pd
import numpy as np
import Orange

# ---------------------------------------------------------
# 1. Převod vstupních dat na Pandas DataFrame
# ---------------------------------------------------------
# in_data.X obsahuje číselnou matici dat z předchozího widgetu.
# Názvy sloupců získáme z in_data.domain.attributes.
df = pd.DataFrame(
    in_data.X, 
    columns=[var.name for var in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 2. Výpočet absolutních rozdílů (Audit zdvihu)
# ---------------------------------------------------------
# Porovnáváme naměřený zdvih senzorem (LiftRight) vůči referenčnímu měření (G1/G2).
# Získáme tak čistý rozdíl v milimetrech.
df["AuditZved_D1"] = df["zdvih [mm]_G1"] - df["LiftRight_D1"]
df["AuditZved_D2"] = df["zdvih [mm]_G2"] - df["LiftRight_D2"]

# ---------------------------------------------------------
# 3. Výpočet relativní odchylky (Rz) s filtrem šumu
# ---------------------------------------------------------
# Pomocí np.where filtrujeme nevýznamné hodnoty. 
# Pokud je naměřený zdvih (LiftRight) menší než 3 mm (absolutně),
# považujeme ho za nezajímavý šum a výsledek je 0. Tím se zároveň chráníme proti dělení nulou.
# V opačném případě počítáme procentuální rozdíl oproti dalšímu referenčnímu bodu.

df["Rz_D1"] = np.where(
    np.abs(df["LiftRight_D1"]) < 3, 
    0, 
    ((df["LiftRight_D1"] - df["zdvih [mm]_G2"]) / df["LiftRight_D1"]) * 100 
)

df["Rz_D2"] = np.where(
    np.abs(df["LiftRight_D2"]) < 3, 
    0, 
    ((df["LiftRight_D2"] - df["zdvih [mm]_G3"]) / df["LiftRight_D2"]) * 100 
)

# ---------------------------------------------------------
# 4. Porovnání dvou stavů (rozdíl odchylek)
# ---------------------------------------------------------
# Zjišťujeme celkový nárůst nebo pokles relativní odchylky mezi dvěma měřeními.
df["PerRz"] = df["Rz_D2"] - df["Rz_D1"]

# ---------------------------------------------------------
# 5. Zpětný převod do formátu Orange
# ---------------------------------------------------------
# Abychom mohli upravená data poslat do dalších widgetů (např. pro zobrazení),
# musíme Pandas tabulku přeložit zpět do "jazyka" Orange.

# Definujeme, že všechny nové i staré sloupce obsahují spojitá čísla (ContinuousVariable)
attributes = [Orange.data.ContinuousVariable(name) for name in df.columns]
domain = Orange.data.Domain(attributes)

# Zabalení dat a odeslání na výstup widgetu
out_data = Orange.data.Table(domain, df.to_numpy())