"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Detailní vizualizace směrové úpravy trati (horizontální posun).
Tento skript funguje jako doplněk k analýze zdvihu. Vykresluje vývoj 
horizontálního zarovnání koleje před zásahem (G1), po prvním (G2) 
a po druhém (G3) měření, včetně odpovídajících zbytků (reziduí).
Slouží k vizuální kontrole, zda stroj trať směrově srovnal, nebo chybu zhoršil.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================================
# 1) Načtení dat
# =========================================================
# Převod vstupní datové matice z Orange do klasické Pandas tabulky.
df = pd.DataFrame(in_data)

# =========================================================
# 2) Výběr sloupců podle fixního pořadí (Indexování)
# =========================================================
# Data načítáme podle jejich fyzické pozice (sloupce 0 až 7).
# Zde se plně soustředíme na parametr "posun" (směrová odchylka).
x          = df[0]   # Osa X: Staničení / poloha na trati (Pos_m)

r_posun_G1 = df[1]   # Směrová poloha před zásahem (původní stav)
r_posun_G2 = df[2]   # Směrová poloha po 1. úpravě
r_posun_G3 = df[3]   # Směrová poloha po 2. úpravě / finální kontrola
Rs_D1      = df[5]   # Residuum posunu 1 (chyba/odchylka po 1. zásahu)
Rs_D2      = df[7]   # Residuum posunu 2 (chyba/odchylka po 2. zásahu)

# =========================================================
# 3) Filtrace zkoumaného úseku (Zoom na detail)
# =========================================================
# Podobně jako u zdvihu, i zde vyřezáváme jen konkrétní úsek, 
# abychom v grafu neviděli jen nepřehlednou změť čar z celé trasy.
xmin = 13900  # Začátek zkoumaného úseku (v metrech)
xmax = 14166  # Konec zkoumaného úseku (v metrech)

# Vytvoření filtru (masky)
mask = (x >= xmin) & (x <= xmax)

# Aplikace filtru na osu X i všechny zkoumané hodnoty
x          = x[mask]
r_posun_G1 = r_posun_G1[mask]
r_posun_G2 = r_posun_G2[mask]
r_posun_G3 = r_posun_G3[mask]
Rs_D1      = Rs_D1[mask]
Rs_D2      = Rs_D2[mask]

# =========================================================
# 4) Vykreslení grafu
# =========================================================
# Příprava širokoúhlého plátna pro dobrou čitelnost detailů
plt.figure(figsize=(14, 7))

# Vykreslení historie směrového posunu a vývoje chyb
plt.plot(x, r_posun_G1, label="Posun [mm] - G1 (Původní)", color="red")
plt.plot(x, r_posun_G2, label="Posun [mm] - G2 (Po 1. zásahu)", color="green")
plt.plot(x, r_posun_G3, label="Posun [mm] - G3 (Finální)", color="purple")

plt.plot(x, Rs_D1,      label="Residuum posunu - D1", color="blue")
plt.plot(x, Rs_D2,      label="Residuum posunu - D2", color="brown")

# Nastavení popisků grafu
plt.title("Vývoj směrového posunu a residuí (G1 -> G3)")
plt.xlabel("Poloha [m]")
plt.ylabel("Akční hodnota / Posun [mm]")

# Mřížka a legenda pro snadnou orientaci v datech
plt.grid(True, linestyle=":")
plt.legend()

# =========================================================
# 5) Uložení výsledku a úklid
# =========================================================
# Vytvoření exportní složky (pokud chybí)
os.makedirs("figures", exist_ok=True)

# Uložení do vektorového PDF formátu (ideální pro vložení do LaTeXu / Wordu)
# tight_layout/bbox_inches ořízne zbytečné prázdné místo.
plt.savefig("figures/Residuum_posunu_1_zasah.pdf", bbox_inches="tight")

# Uvolnění paměti RAM po vykreslení (dobrá praxe pro běh ve smyčkách)
plt.close()