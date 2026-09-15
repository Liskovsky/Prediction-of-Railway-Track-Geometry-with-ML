"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Detailní vizualizace zborcení koleje (Twist).
Zborcení je kritický bezpečnostní parametr (rychlá změna příčného sklonu),
který může vést k vykolejení. Skript porovnává velikost této vady po 
prvním zásahu (D1), po druhém zásahu (D2) a vyčísluje výsledný rozdíl (RTwist).
Graficky tak dokládá efektivitu opravy nejnebezpečnějších vad trati.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================================
# 1) Načtení dat
# =========================================================
# Převod datové matice z uzlu Orange na standardní Pandas DataFrame.
df = pd.DataFrame(in_data)

# =========================================================
# 2) Výběr sloupců (Mapování parametrů zborcení)
# =========================================================
# Data načítáme podle jejich pozice, což odpovídá fixní struktuře z předchozích uzlů.
x        = df[0]   # Osa X: Poloha na trati (Pos_m)
Twist_D1 = df[1]   # Zborcení po 1. podbíjecím cyklu (D1)
Twist_D2 = df[2]   # Zborcení po 2. podbíjecím cyklu (D2)

# Změna zborcení (Residuum). Předchozí skripty (kde se počítalo s absolutními 
# hodnotami) zajistily, že vidíme skutečný úbytek nebo nárůst závažnosti vady.
RTwist   = df[3]   

# =========================================================
# 3) Filtrace zkoumaného úseku (Extrémní detail)
# =========================================================
# Zborcení se často hodnotí na velmi krátkých bázích. Zde proto filtrujeme
# pouhých 50 metrů trati (13,950 km až 14,000 km), abychom viděli přesný 
# průběh vady metr po metru.
xmin = 13950
xmax = 14000

# Maska pro oříznutí datového rámce na zadaný interval
mask = (x >= xmin) & (x <= xmax)

# Aplikace filtru na všechny proměnné
x        = x[mask]
Twist_D1 = Twist_D1[mask]
Twist_D2 = Twist_D2[mask]
RTwist   = RTwist[mask]

# =========================================================
# 4) Vykreslení grafu
# =========================================================
# Příprava širokoúhlého plátna pro maximální přehlednost
plt.figure(figsize=(14, 7))

# Vykreslení vývoje zborcení
plt.plot(x, Twist_D1, label="Zborcení po 1. zásahu (Twist_D1)", color="red")
plt.plot(x, Twist_D2, label="Zborcení po 2. zásahu (Twist_D2)", color="blue")
plt.plot(x, RTwist,   label="Změna zborcení (RTwist)",          color="green")

# Doplnění kontextu (Titulky, osy)
plt.title("Průběh zborcení koleje (Bezpečnostní parametr)")
plt.xlabel("Poloha [m]")
plt.ylabel("Zborcení [mm/m]")  # Zborcení bývá typicky uváděno jako poměr/milimetry

# Přidání orientační sítě a vysvětlivek
plt.grid(True, linestyle=":")
plt.legend()

# =========================================================
# 5) Export a úklid paměti
# =========================================================
# Vytvoření cílové složky, pokud neexistuje
os.makedirs("figures", exist_ok=True)

# Export vektorového grafu do PDF pro dokonalou ostrost v reportech
plt.savefig("figures/Prubeh_zborceni_koleje.pdf", bbox_inches="tight")

# Uzavření grafu a uvolnění operační paměti
plt.close()