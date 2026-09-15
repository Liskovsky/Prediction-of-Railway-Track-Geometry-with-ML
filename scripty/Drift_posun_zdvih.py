"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Výpočet "driftu" – tedy samovolného posunu a sedání trati v čase.
Skript porovnává geodetická nebo měřící data z různých časových období (G1, G2, G3)
a počítá rozdíly ve vertikálním směru (zdvih/sedání) i horizontálním směru (posun).
Pomáhá tak sledovat degradaci geometrie trati.
"""

import pandas as pd
import numpy as np
import Orange

# ---------------------------------------------------------
# 1. Převod vstupních dat z Orange do Pandas DataFrame
# ---------------------------------------------------------
# Načteme pouze číselnou matici dat (in_data.X) a přiřadíme 
# jí názvy sloupců z metadat předchozího widgetu.
df = pd.DataFrame(
    in_data.X, 
    columns=[var.name for var in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 2. Výpočet Driftu (sedání a posun v čase)
# ---------------------------------------------------------
# G1, G2, G3 představují různé časové řezy (např. před opravou, po opravě, za 3 měsíce).
# Vypočítáme čistý rozdíl (deltu) mezi těmito stavy.
# Písmeno Z značí osu Z (Zdvih/výška), písmeno S značí Směr (Posun/horizontální poloha).

# Vývoj mezi třetím a druhým měřením (Fáze D2)
# Zjišťujeme, o kolik milimetrů se trať pohnula výškově a směrově.
df["DriftZ_D2"] = df["zdvih [mm]_G3"] - df["zdvih [mm]_G2"]
df["DriftS_D2"] = df["posun [mm]_G3"] - df["posun [mm]_G2"]

# Vývoj mezi druhým a prvním měřením (Fáze D1)
# Stejná logika pro předchozí časový úsek.
df["DriftZ_D1"] = df["zdvih [mm]_G2"] - df["zdvih [mm]_G1"]
df["DriftS_D1"] = df["posun [mm]_G2"] - df["posun [mm]_G1"]

# ---------------------------------------------------------
# 3. Zpětný převod výsledků do formátu Orange
# ---------------------------------------------------------
# Abychom spočítané drifty mohli dál analyzovat (např. v grafech nebo modelech),
# vytvoříme novou definici dat.

# Zadefinujeme, že všechny sloupce v naší tabulce obsahují spojitá čísla (ContinuousVariable).
attributes = [Orange.data.ContinuousVariable(name) for name in df.columns]
domain = Orange.data.Domain(attributes)

# Zabalíme Pandas tabulku (převedenou na rychlé NumPy pole) zpět do Orange formátu 
# a pošleme ven z widgetu jako out_data.
out_data = Orange.data.Table(domain, df.to_numpy())