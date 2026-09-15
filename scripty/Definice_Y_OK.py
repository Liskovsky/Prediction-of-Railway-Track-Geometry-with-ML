"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Vytvoření cílové proměnné (targetu) pro strojové učení z finálního 
kontrolního měření (G4). Vyhodnocuje, zda výsledný stav trati splňuje přísné 
stavební tolerance. Následně extrémně ořeže data, aby zabránil tzv. "Data Leakage" 
(aby model při trénování nepodváděl nakukováním do budoucích dat).
"""

import numpy as np
import pandas as pd
import Orange

# ---------------------------------------------------------
# 1. Nastavení přísných tolerancí pro finální stav (v milimetrech)
# ---------------------------------------------------------
# Cílem je, aby odchylka trati byla co nejblíže nule. 
# Zde definujeme, co ještě považujeme za "dobrý výsledek" (OK).
TOL_Z = 5.0  # Maximální povolená odchylka ve zdvihu (vertikálně)
TOL_S = 10.0 # Maximální povolená odchylka v posunu (horizontálně)

# ---------------------------------------------------------
# 2. Načtení dat z měření G4_Control
# ---------------------------------------------------------
# Převod vstupní číselné matice dat z Orange do Pandas DataFrame.
df = pd.DataFrame(
    in_data.X, 
    columns=[v.name for v in in_data.domain.attributes]
)

# ---------------------------------------------------------
# 3. Výpočet cílové proměnné (Y_OK)
# ---------------------------------------------------------
# Vytváříme "známku" pro strojové učení: 
# 1 = Úsek je v pořádku (odchylky v obou osách se vlezly do tolerance).
# 0 = Úsek nevyhovuje (odchylka překročila limit TOL_Z nebo TOL_S).
# Používáme absolutní hodnoty (.abs()), protože nás zajímá velikost chyby, ne její směr.
df["Y_OK"] = (
    (df["zdvih [mm]_G4"].abs() <= TOL_Z) & 
    (df["posun [mm]_G4"].abs() <= TOL_S)
).astype(int)

# ---------------------------------------------------------
# 4. Prevence Data Leakage (Úniku informací z budoucnosti)
# ---------------------------------------------------------
# TOTO JE KLÍČOVÝ KROK PRO STROJOVÉ UČENÍ. 
# Aby se model naučil předpovídat kvalitu G4 na základě starších dat (D1, D2 atd.),
# nesmí mít k naměřeným datům z G4 přístup. Kdybychom je v tabulce nechali, model 
# by "podváděl" (Data Leakage) a jeho reálná přesnost by byla k ničemu.
# Proto z celé tabulky zachráníme JEN pozici (Pos_m) a náš výsledek (Y_OK).

# Definujeme staničení (Pos_m) jako běžné číslo (ContinuousVariable).
attr_pos = Orange.data.ContinuousVariable("Pos_m")
# Definujeme Y_OK jako kategorii/třídu (DiscreteVariable) s hodnotami "0" a "1".
# Tím Orange říkáme: "Toto je to, co máš předpovídat."
class_var = Orange.data.DiscreteVariable("Y_OK", values=["0", "1"])

# Sestavíme novou strukturu tabulky s cílovou proměnnou (class_vars).
domain = Orange.data.Domain([attr_pos], class_vars=[class_var])

# ---------------------------------------------------------
# 5. Sestavení výstupní Orange tabulky
# ---------------------------------------------------------
# Vytažení čisté pozice. .reshape(-1, 1) zajistí, že z jednoho řádku čísel
# uděláme klasický sloupec, jaký Orange vyžaduje.
X = df["Pos_m"].to_numpy(dtype=float).reshape(-1, 1)

# Vytažení cílových kategorií (musí být převedeny na text pro DiscreteVariable).
y = df["Y_OK"].astype(str).to_numpy()

# Složení zredukované a bezpečné tabulky pro trénování modelů.
out_data = Orange.data.Table(domain, X, y)