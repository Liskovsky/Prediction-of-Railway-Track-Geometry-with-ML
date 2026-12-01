"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Načte hrubá data o staničení, posunu a zdvihu, vybere specifický úsek trati,
dopočítá (interpoluje) chybějící hodnoty po 25 cm a výsledek vizualizuje a uloží
do složky Stažené soubory (Downloads) jako PNG a PDF.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Knihovna specifická pro Orange pro převod dat
from Orange.data.pandas_compat import table_to_frame

# Výstup zůstává pro případné další widgety v Orange beze změny
out_data = in_data

if in_data is None:
    print("Do widgetu Python Script nevstupují žádná data.")
else:
    # ---------------------------------------------------------
    # 1. Převod Orange tabulky na Pandas DataFrame
    # ---------------------------------------------------------
    # Převedeme interní formát Orange na Pandas DataFrame,
    # se kterým se v Pythonu pracuje mnohem pohodlněji.
    df = table_to_frame(in_data)
    df.columns = [str(column).strip() for column in df.columns]

    # Definice sloupců, které pro výpočet nezbytně potřebujeme
    required_columns = [
        "stan [km]",
        "posun [mm]",
        "zdvih [mm]"
    ]

    # Zjistíme, jestli nám nějaký požadovaný sloupec nechybí
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print("Chybějí sloupce:", missing_columns)
        print("Dostupné sloupce:", df.columns.tolist())
    else:
        # ---------------------------------------------------------
        # 2. Čištění a příprava dat
        # ---------------------------------------------------------
        # Převedeme hodnoty na čísla a případné chyby nahradíme za NaN (neznámá hodnota)
        for column in required_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        # Smažeme řádky, kde chybí hodnoty
        df = df.dropna(subset=required_columns)

        # Data seřadíme podle kilometrů a odstraníme případná duplicitní měření na stejném místě
        df = (
            df.sort_values("stan [km]")
              .drop_duplicates(subset=["stan [km]"])
              .copy()
        )

        if len(df) < 2:
            print("Pro interpolaci jsou potřeba alespoň dva body.")
        else:
            # ---------------------------------------------------------
            # 3. Výběr zobrazovaného úseku
            # ---------------------------------------------------------
            # Pokusíme se vyříznout konkrétní úsek (zde 13.88 až 14.00 km)
            min_km = 13.88
            max_km = 14.00

            df_plot = df[
                (df["stan [km]"] >= min_km) & 
                (df["stan [km]"] <= max_km)
            ].copy()

            # Záchranná brzda: Pokud námi zvolený úsek v datech vůbec není,
            # skript nespadne, ale automaticky si vezme prvních dostupných cca 120 metrů.
            if df_plot.empty:
                min_km = float(df["stan [km]"].min())
                max_km = min(
                    min_km + 0.120,
                    float(df["stan [km]"].max())
                )

                df_plot = df[
                    (df["stan [km]"] >= min_km) & 
                    (df["stan [km]"] <= max_km)
                ].copy()

                print("Původně nastavený úsek nebyl nalezen.")
                print(f"Použit automatický úsek {min_km:.5f}–{max_km:.5f} km.")

            if len(df_plot) < 2:
                print("Ve vybraném úseku nejsou alespoň dva body.")
            else:
                # ---------------------------------------------------------
                # 4. RAW data (Příprava pro matematické operace)
                # ---------------------------------------------------------
                # Převedeme sloupce z Pandas do rychlých polí (arrays) pro knihovnu NumPy
                stan_raw = df_plot["stan [km]"].to_numpy(dtype=float)
                posun_raw = df_plot["posun [mm]"].to_numpy(dtype=float)
                zdvih_raw = df_plot["zdvih [mm]"].to_numpy(dtype=float)

                # ---------------------------------------------------------
                # 5. Zjemnění dat: Interpolace po 0.25 m
                # ---------------------------------------------------------
                # Původní měření mohou být daleko od sebe. Vytvoříme proto novou "hustou"
                # síť bodů s krokem 25 cm (0.00025 km).
                step_km = 0.25 / 1000

                grid_km = np.arange(
                    stan_raw.min(),
                    stan_raw.max() + step_km / 2,
                    step_km
                )

                # Pro tyto nové body dopočítáme (interpolujeme) hodnoty posunu a zdvihu
                # na základě okolních známých ("hrubých") bodů.
                posun_interp = np.interp(grid_km, stan_raw, posun_raw)
                zdvih_interp = np.interp(grid_km, stan_raw, zdvih_raw)

                # ---------------------------------------------------------
                # 6. Vykreslení grafu
                # ---------------------------------------------------------
                # Vytvoříme dva grafy pod sebou (sdílejí osu X pro stejné staničení)
                fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 8), sharex=True)
                fig.suptitle(
                    "Interpolovaná vs. neinterpolovaná data (posun + zdvih)",
                    fontsize=16, fontweight="bold", y=0.98
                )

                ax_posun = axes[0]
                ax_zdvih = axes[1]

                # =========================================================
                # Graf 1: POSUN
                # =========================================================
                # Malé tečky: Naše nová, dopočítaná hustá síť
                ax_posun.scatter(
                    grid_km, posun_interp, color="navy", s=8, alpha=0.20,
                    label="Body jemného rastru (interpolace)", zorder=3
                )
                
                # Velké body: Skutečně naměřená hrubá data
                ax_posun.scatter(
                    stan_raw, posun_raw, color="red", s=90, edgecolor="black",
                    linewidth=1.2, label="Posun – Hrubé měření", zorder=6
                )

                # Svislé čáry pro snazší orientaci, kde přesně proběhlo měření
                for x_value in stan_raw:
                    ax_posun.axvline(x=x_value, color="gray", linewidth=0.45, alpha=0.18, zorder=1)

                ax_posun.set_ylabel("Posun [mm]", fontsize=12)
                ax_posun.grid(True, linestyle=":", linewidth=0.8, alpha=0.65)
                ax_posun.legend(loc="best", framealpha=0.95)

                # =========================================================
                # Graf 2: ZDVIH
                # =========================================================
                # Obdobný postup jako u posunu
                ax_zdvih.scatter(
                    grid_km, zdvih_interp, color="darkgreen", s=8, alpha=0.20,
                    label="Body jemného rastru (interpolace)", zorder=3
                )
                
                ax_zdvih.scatter(
                    stan_raw, zdvih_raw, color="orange", s=90, edgecolor="black",
                    linewidth=1.2, label="Zdvih – Hrubé měření", zorder=6
                )

                for x_value in stan_raw:
                    ax_zdvih.axvline(x=x_value, color="gray", linewidth=0.45, alpha=0.18, zorder=1)

                ax_zdvih.set_xlabel("Poloha [km]", fontsize=12)
                ax_zdvih.set_ylabel("Zdvih [mm]", fontsize=12)
                ax_zdvih.grid(True, linestyle=":", linewidth=0.8, alpha=0.65)
                ax_zdvih.legend(loc="best", framealpha=0.95)

                # Zobrazení celého čísla staničení bez matoucího offsetu na ose X
                ax_zdvih.ticklabel_format(axis="x", style="plain", useOffset=False)

                # Nastavení okrajů grafu, aby body nebyly úplně nalepené na kraji
                ax_posun.set_xlim(stan_raw.min() - step_km * 2, stan_raw.max() + step_km * 2)

                fig.tight_layout(rect=[0, 0, 1, 0.95])

                # ---------------------------------------------------------
                # 7. Uložení výsledků
                # ---------------------------------------------------------
                # Automatické vyhledání systémové složky "Downloads" (Stažené soubory)
                output_directory = os.path.join(os.path.expanduser("~"), "Downloads")
                os.makedirs(output_directory, exist_ok=True)

                # Příprava cest pro PNG a PDF
                output_png = os.path.join(output_directory, "Interpolace_Hrubé_vs_025m.png")
                output_pdf = os.path.join(output_directory, "Interpolace_Hrubé_vs_025m.pdf")

                # Uložení (vysoké DPI zajistí ostrost obrázku)
                fig.savefig(output_png, dpi=250, bbox_inches="tight")
                fig.savefig(output_pdf, format="pdf", bbox_inches="tight")

                print("\nGraf byl úspěšně vytvořen a uložen.")
                print(f"Počet původních hrubých bodů: {len(stan_raw)}")
                print(f"Počet nových interpolovaných bodů: {len(grid_km)}")
                print(f"PNG uloženo v: {output_png}")
                print(f"PDF uloženo v: {output_pdf}")

                # Finální zobrazení grafu na obrazovku
                plt.show()