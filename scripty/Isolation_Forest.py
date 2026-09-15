"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: Detekce anomálií pomocí strojového učení (Isolation Forest).
Skript automaticky vyhledává nestandardní chování trati na základě fyzikálních 
parametrů. Obsahuje velmi přísný "bezpečný filtr", který do modelu pustí 
pouze čisté fyzikální/geometrické odezvy, a zakáže přístup k absolutní poloze 
nebo výsledkům budoucí kontroly (prevence Data Leakage).
"""

import pandas as pd
import numpy as np
import Orange

# Import samotného AI modelu pro hledání anomálií
from sklearn.ensemble import IsolationForest

if in_data is None:
    out_data = None
    print("Čekám na data z předchozího uzlu...")
else:
    # =========================================================================
    # --- 1) Převod Orange dat na Pandas DataFrame ---
    # =========================================================================
    def to_df(table: Orange.data.Table) -> pd.DataFrame:
        """Bezpečně sloučí atributy, cílové proměnné i metadata do jedné tabulky."""
        df = pd.DataFrame(table.X, columns=[v.name for v in table.domain.attributes])

        for cv in table.domain.class_vars:
            df[cv.name] = table.get_column(cv)

        for mv in table.domain.metas:
            df[mv.name] = table.get_column(mv)

        return df

    df = to_df(in_data)

    # =========================================================================
    # --- 2) Výběr příznaků pro Isolation Forest (BEZPEČNÝ FILTR) ---
    # =========================================================================
    # Model se nesmí učit z toho, "kde" se nachází (Pos, stan), ani z toho, 
    # jak dopadla kontrola (Y_OK, G4). Musí odhalit anomálii čistě z fyziky.
    exclude_keywords = ["G4", "Y_OK", "Pos", "stan", "Selected", "IF_"]

    feature_cols = []
    for c in df.columns:
        # 1. Zkontrolujeme, že název sloupce neobsahuje žádné zakázané slovo
        is_safe = all(keyword not in c for keyword in exclude_keywords)
        
        # 2. Nepustíme do modelu surová geodetická měření (ta by model mátla, 
        #    zajímá nás např. Drift, Zborcení, Asymetrie, nikoliv absolutní nadmořská výška).
        is_not_raw_geo = "zdvih [mm]" not in c and "posun [mm]" not in c
        
        if is_safe and is_not_raw_geo and pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)

    if len(feature_cols) == 0:
        out_data = None
        raise ValueError("Nenašel jsem žádné numerické feature sloupce pro Isolation Forest.")

    # TRANSPARENTNOST / AUDIT: Výpis toho, co přesně šlo do AI modelu.
    # Důležité pro obhajobu řešení, aby model nebyl jen "černá skříňka".
    print("=== VSTUPY DO ISOLATION FORESTU ===")
    for f in sorted(feature_cols):
        print(f"- {f}")
    print("===================================")

    # Příprava dat: Isolation Forest neumí pracovat s prázdnými buňkami (NaN).
    # Chybějící hodnoty proto neutrálně vyplníme mediánem daného sloupce.
    X_model = df[feature_cols].copy()
    X_model = X_model.fillna(X_model.median(numeric_only=True))

    # =========================================================================
    # --- 3) Isolation Forest (Hledání anomálií) ---
    # =========================================================================
    # Inicializace modelu: 
    # - n_estimators: počet "stromů", které hledají odchylky.
    # - contamination="auto": model si sám určí, jaké procento dat považuje za anomálii.
    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",  
        random_state=42
    )
    
    # "Naučení" modelu na našich datech
    iso.fit(X_model.to_numpy())

    # Zápis výsledků zpět do tabulky:
    # IF_score: Čím nižší (zápornější) číslo, tím větší anomálie.
    # IF_flag:  1 = normální chování, -1 = detekována anomálie!
    df["IF_score"] = iso.decision_function(X_model.to_numpy())
    df["IF_flag"] = iso.predict(X_model.to_numpy())

    # =========================================================================
    # --- 4) Sestavení čistého výstupu pro Orange ---
    # =========================================================================
    # Nová struktura dat zajistí, že si další modely nespletou skóre anomálie
    # s běžným měřením nebo výstupní známkou.

    # 1. Atributy (Features): Čisté fyzikální sloupce + nové IF skóre
    attr_names = feature_cols + ["IF_score"]
    attr_vars = [Orange.data.ContinuousVariable(c) for c in attr_names]

    # 2. IF_flag uložíme jako kategorii (-1, 1) do metadat (ochrana před zneužitím jinými modely)
    if_flag_var = Orange.data.DiscreteVariable("IF_flag", values=["-1", "1"])

    # 3. Cílová proměnná (Target) - pokud už v datech máme Y_OK, zachováme ho
    class_var = None
    if "Y_OK" in df.columns:
        class_var = Orange.data.DiscreteVariable("Y_OK", values=["0", "1"])

    # 4. Metadata: Všechno ostatní, co nebylo využito k predikci (staničení, polohy, raw data)
    used = set(attr_names) | {"IF_flag"}
    if class_var is not None:
        used |= {"Y_OK"}

    meta_cols = [c for c in df.columns if c not in used]
    meta_vars = []
    for c in meta_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            meta_vars.append(Orange.data.ContinuousVariable(c))
        else:
            meta_vars.append(Orange.data.StringVariable(c))

    # Finální sestavení matic a odeslání ven
    domain = Orange.data.Domain(attr_vars, class_var, metas=[if_flag_var] + meta_vars)

    X_parts = [df[feature_cols].to_numpy(dtype=float), df[["IF_score"]].to_numpy(dtype=float)]
    X_out = np.hstack(X_parts)

    Y_out = df["Y_OK"].astype(int).astype(str).to_numpy() if class_var is not None else None

    metas_parts = [df["IF_flag"].astype(int).astype(str).to_numpy().reshape(-1, 1)]
    if len(meta_cols) > 0:
        meta_matrix = []
        for c in meta_cols:
            if pd.api.types.is_numeric_dtype(df[c]):
                meta_matrix.append(df[c].to_numpy(dtype=float))
            else:
                meta_matrix.append(df[c].astype(str).to_numpy())
        metas_parts.append(np.column_stack(meta_matrix))

    M_out = np.hstack(metas_parts) if metas_parts else None

    out_data = Orange.data.Table(domain, X_out, Y_out, M_out)

    # Výpis pro kontrolu
    n_anom = int((df["IF_flag"] == -1).sum())
    print(f"Detekce hotova. Nalezeno {n_anom} potenciálních anomálií.")