"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Vizualizace asymetrie zdvihu (příčného sklonu) během prvního zásahu (D1).
Skript porovnává, jak moc stroj zvedal levý kolejnicový pás oproti pravému, 
a vyčísluje jejich rozdíl (asymetrii). Slouží k vizuální kontrole, zda 
nedochází k nechtěnému naklánění trati nebo k chybám v nivelaci.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================================
# 1) Načtení dat a mapování sloupců
# =========================================================
# Převod dat z prostředí Orange do Pandas tabulky.
df = pd.DataFrame(in_data)

# Vytažení konkrétních sloupců na základě jejich přesné pozice (indexu).
x            = df[0]   # Osa X: Staničení / poloha na trati (Pos_m)
LiftLeft_D1  = df[1]   # Zdvih levého kolejnicového pásu strojem
LiftRight_D1 = df[2]   # Zdvih pravého kolejnicového pásu strojem

# ZAsym (Asymetrie) je rozdíl mezi levou a pravou stranou 
# (ZAsym = LiftLeft_D1 - LiftRight_D1). Odhaluje příčné deformace.
ZAsym        = df[3]   

# =========================================================
# 2) Filtrace úseku (Zoom na detail)
# =========================================================
# Zacílení na konkrétní problematický nebo testovací úsek.
# Zde se díváme na 120 metrů trati (mezi 13,880 km a 14,000 km).
xmin = 13880
xmax = 14000

# Vytvoření filtru (masky) pro výběr dat pouze ze zadaného intervalu
mask = (x >= xmin) & (x <= xmax)

# Oříznutí dat (vyfiltrujeme jen hodnoty, kde platí naše maska)
x            = x[mask]
LiftLeft_D1  = LiftLeft_D1[mask]
LiftRight_D1 = LiftRight_D1[mask]
ZAsym        = ZAsym[mask]

# =========================================================
# 3) Vykreslení grafu
# =========================================================
# Nastavení širokoúhlého plátna (14x7 palců) pro detailní zobrazení
plt.figure(figsize=(14, 7))

# Vykreslení křivek obou kolejnicových pásů a výsledné asymetrie
plt.plot(x, LiftLeft_D1,  label="Zdvih - Levý pás (LiftLeft_D1)",  color="red")
plt.plot(x, LiftRight_D1, label="Zdvih - Pravý pás (LiftRight_D1)", color="blue")
plt.plot(x, ZAsym,        label="Asymetrie (Levý - Pravý)",        color="green")

# Přidání titulků a popisků os
plt.title("Asymetrie zdvihu při prvním zásahu podbíječky (D1)")
plt.xlabel("Poloha [m]")
plt.ylabel("Zdvih / Rozdíl [mm]")

# Mřížka pro snazší čtení hodnot a legenda
plt.grid(True, linestyle=":")
plt.legend()

# =========================================================
# 4) Uložení výsledku a úklid
# =========================================================
# Zajištění existence složky "figures" pro exporty
os.makedirs("figures", exist_ok=True)

# Export grafu jako vektorového PDF (ideální kvalita pro tisk a reporty)
# Parametr bbox_inches="tight" automaticky ořízne přebytečné bílé okraje.
plt.savefig("figures/Asymetrie_zdvihu_D1.pdf", bbox_inches="tight")

# Vyčištění paměti RAM zavřením grafu (nutné při zpracování více dat)
plt.close()