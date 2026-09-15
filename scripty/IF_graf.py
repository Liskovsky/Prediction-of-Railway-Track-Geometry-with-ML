"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Vizuální validace modelu Isolation Forest.
Tento skript generuje histogram porovnávající skóre anomálnosti (IF_score) 
pro úseky, které prošly (Y_OK=1), a ty, které neprošly (Y_OK=0) finální kontrolou.
Graf je formátován v publikační kvalitě (vektorové PDF, zvětšené fonty) 
připravený pro přímé vložení do závěrečné zprávy, diplomové práce nebo LaTeXu.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import Orange

# =========================================================================
# --- 1) Načtení dat z prostředí Orange ---
# =========================================================================
if in_data is not None:
    # Extrakce atributů (features)
    df = pd.DataFrame(in_data.X, columns=[v.name for v in in_data.domain.attributes])
    
    # Extrakce cílové proměnné (target)
    for cv in in_data.domain.class_vars:
        df[cv.name] = in_data.get_column(cv)
        
    # =========================================================================
    # --- 2) Kontrola vstupů a příprava plátna ---
    # =========================================================================
    # Ujistíme se, že předchozí uzly správně spočítaly jak anomálie, tak cílový stav
    if "IF_score" in df.columns and "Y_OK" in df.columns:
        
        # Nastavení globální velikosti fontů pro výbornou čitelnost v tištěném PDF.
        # Toto je klíčové pro akademické a firemní reporty, kde standardní 
        # malý font z Matplotlibu bývá nečitelný.
        plt.rcParams.update({
            'font.size': 16,          # Základní velikost textu
            'axes.titlesize': 20,     # Titulek grafu
            'axes.labelsize': 18,     # Názvy os (X, Y)
            'xtick.labelsize': 14,    # Čísla na ose X
            'ytick.labelsize': 14,    # Čísla na ose Y
            'legend.fontsize': 16     # Text v legendě
        })

        # Vytvoření širokoúhlého plátna pro graf
        fig, ax = plt.subplots(figsize=(12, 7))

        # =========================================================================
    # --- 3) Zpracování dat a vizualizace ---
    # =========================================================================
        # Zajištění, že cílová proměnná je číslo (občas dojde z Orange jako text/kategorie)
        df["Y_OK"] = pd.to_numeric(df["Y_OK"], errors="coerce")
        
        # Rozdělení skóre anomálnosti na dva tábory:
        # scores_0: Úseky, které nakonec NEVYHOVĚLY toleranci (Rizikové)
        # scores_1: Úseky, které nakonec VYHOVĚLY toleranci (OK)
        scores_0 = df[df["Y_OK"] == 0]["IF_score"].dropna()
        scores_1 = df[df["Y_OK"] == 1]["IF_score"].dropna()

        # Vykreslení překrývajícího se histogramu. 
        # Předáním obou seznamů do jednoho pole zajistíme vykreslení sloupců úhledně vedle sebe.
        ax.hist(
            [scores_0, scores_1], 
            bins=30, 
            color=["#3498db", "#e74c3c"], 
            label=["0 - Rizikový (Nevyhověl)", "1 - Vyhovující (OK)"]
        )

        # =========================================================================
        # --- 4) Úprava popisků a legendy ---
        # =========================================================================
        ax.set_title("Distribuce skóre anomálnosti (Isolation Forest)")
        # Připomenutí čtenářům: v algoritmu Isolation Forest znamená ZÁPORNĚJŠÍ číslo VĚTŠÍ anomálii.
        ax.set_xlabel("IF_score (nižší hodnota = větší anomálie)")
        ax.set_ylabel("Četnost (počet úseků)")

        ax.legend(title="Skutečný stav v G4")

        # =========================================================================
        # --- 5) Export v publikační kvalitě ---
        # =========================================================================
        # Uložení do vektorového PDF zabrání rozmazání při přibližování (zoomování) v dokumentu.
        # POZNÁMKA: Pro spuštění na jiném PC je nutné upravit absolutní cestu.
        save_path = r"C:\Users\matyv\Downloads\IF_score_distribuce.pdf"
        
        # Oříznutí přebytečných bílých okrajů před uložením
        plt.tight_layout()
        plt.savefig(save_path, format="pdf", bbox_inches="tight")
        
        print(f"Graf byl úspěšně vygenerován a uložen do: {save_path}")
        
    else:
        print("CHYBA: Sloupce IF_score nebo Y_OK chybí v datech. Zkontroluj propojení uzlů.")