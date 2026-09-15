"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Detailní vizualizace prvního zásahu podbíječky (výškové úpravy koleje).
Skript načte data, vyřízne konkrétní úsek trati (zoom) a vykreslí do grafu 
stav před zásahem, samotný zásah stroje, stav po zásahu a výpočet residua 
(zbytkové odchylky). Výsledek ukládá jako vektorové PDF pro reporty.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================================
# 1) Načtení dat
# =========================================================
# Jednoduchý převod vstupních dat na Pandas DataFrame.
# V tomto případě skript spoléhá na to, že data přicházejí v předem 
# daném pořadí (podobně jako sloupce v Excelu).
df = pd.DataFrame(in_data)

# =========================================================
# 2) Výběr sloupců podle fixního pořadí (Indexování)
# =========================================================
# Namísto názvů (které se mohly měnit) zde mapujeme sloupce 
# přímo podle jejich pozice (0, 1, 2...). 
x             = df[0]   # Osa X: Poloha na trati (Pos_m)

# Osa Y: Geodetická měření a data ze stroje
r_zdvih_G1    = df[1]   # Stav geometrie PŘED zásahem
LiftRight_D1  = df[2]   # Zásah stroje (o kolik trať zvedal)
r_zdvih_G2    = df[3]   # Stav geometrie PO 1. zásahu
LiftRight_D2  = df[4]   # Zásah stroje ve 2. kole (zde nevykreslujeme)
r_zdvih_G3    = df[5]   # Finální stav geometrie
Rz_D1         = df[6]   # Residuum zdvihu 1 (relativní chyba)
Rz_D2         = df[7]   # Residuum zdvihu 2

# =========================================================
# 3) Filtrace zkoumaného úseku (Zoom na detail)
# =========================================================
# Analyzujeme pouze konkrétní defekt nebo úsek trati (od - do).
# Zabráníme tím vykreslení desítek kilometrů dat do jednoho nepřehledného grafu.
xmin = 13900  # Počáteční staničení v metrech
xmax = 14166  # Koncové staničení v metrech

# Vytvoření "masky" (filtru), která vybere jen řádky v daném intervalu
mask = (x >= xmin) & (x <= xmax)

# Aplikace filtru na všechny proměnné (vyřízneme jen náš úsek)
x             = x[mask]
r_zdvih_G1    = r_zdvih_G1[mask]
LiftRight_D1  = LiftRight_D1[mask]
r_zdvih_G2    = r_zdvih_G2[mask]
LiftRight_D2  = LiftRight_D2[mask]
r_zdvih_G3    = r_zdvih_G3[mask]
Rz_D1         = Rz_D1[mask]
Rz_D2         = Rz_D2[mask]

# =========================================================
# 4) Vykreslení grafu
# =========================================================
# Založení plátna o rozměrech 14x7 palců (širokoúhlý formát)
plt.figure(figsize=(14, 7))

# Vykreslení jednotlivých křivek. Barvy jsou voleny tak, aby 
# odlišily různé fáze měření a zásahu.
plt.plot(x, r_zdvih_G1,   label="Zdvih [mm] - G1 (Před zásahem)", color="red")
plt.plot(x, LiftRight_D1, label="Zdvih stroje - D1",              color="blue")
plt.plot(x, r_zdvih_G2,   label="Zdvih [mm] - G2 (Po zásahu)",    color="green")
plt.plot(x, Rz_D1,        label="Residuum zdvihu (Chyba D1)",     color="brown")

# Popisky os a grafu
plt.title("Residuum zdvihu pro 1. zásah (Zhodnocení efektivity podbíjení)")
plt.xlabel("Poloha [m]")
plt.ylabel("Akční hodnota / Zdvih [mm]")

# Přidání mřížky pro snazší odečítání hodnot a zobrazení legendy
plt.grid(True, linestyle=":")
plt.legend()

# =========================================================
# 5) Uložení výsledku a úklid paměti
# =========================================================
# Vytvoříme složku "figures", pokud ještě neexistuje 
# (exist_ok=True zabrání pádu skriptu, pokud už složka existuje).
os.makedirs("figures", exist_ok=True)

# Uložení do formátu PDF (vektorová grafika = ideální pro tisk a přibližování)
# bbox_inches="tight" ořízne zbytečné bílé okraje kolem grafu.
plt.savefig("figures/Residuum_zdvihu_1_zasah.pdf", bbox_inches="tight")

# Důležitý krok: zavření grafu vyčistí paměť (RAM). Zabrání to zpomalení 
# počítače, pokud by tento skript běžel v Orange opakovaně (např. ve smyčce).
plt.close()