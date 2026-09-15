"""
Skript pro widget Python Script v prostředí Orange Data Mining.
Účel: HLAVNÍ INTEGRAČNÍ UZEL (Master Merge).
Tento skript bezpečně spojuje všechny předchozí datové sady (měření D1, D2 atd.) 
do jedné finální tabulky připravené pro strojové učení. 
Obsahuje pokročilé kontroly duplicit, zarovnává data přesně podle polohy (Pos_m)
a provádí striktní filtraci budoucích dat (G4), aby absolutně zamezil Data Leakage.
"""

import pandas as pd
import numpy as np
import Orange


# ============================================
# POMOCNÉ FUNKCE (Základní stavební kameny)
# ============================================

def normalize_pos_m(series):
    """
    Sjednotí formát polohy trati (staničení). 
    Nahrazuje čárky za tečky a převádí text na čísla. Bez tohoto kroku 
    by se tabulky nemusely správně spojit.
    """
    return pd.to_numeric(
        pd.Series(series)
        .astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip(),
        errors="coerce"
    ).round(3)


def to_df(table):
    """
    Bezpečný převodník z Orange Table do Pandas DataFrame.
    Rozpozná a správně zařadí klasická data, cílové proměnné i metadata.
    """
    if not isinstance(table, Orange.data.Table):
        return None

    try:
        df = pd.DataFrame(
            table.X,
            columns=[v.name for v in table.domain.attributes]
        )

        for cv in table.domain.class_vars:
            df[cv.name] = table.get_column(cv)

        for mv in table.domain.metas:
            df[mv.name] = table.get_column(mv)

        if "Pos_m" in df.columns:
            df["Pos_m"] = normalize_pos_m(df["Pos_m"])

        return df

    except Exception as e:
        print(f"VAROVÁNÍ: nepodařilo se převést jednu tabulku: {e}")
        return None


def merge_by_pos(base_df, other_df, table_index):
    """
    Pokročilé slučování tabulek.
    Nespojuje data jen tupě "vedle sebe", ale precizně je zarovnává 
    podle konkrétního metru na trati (Pos_m).
    Pokud se ve dvou tabulkách vyskytne stejný sloupec, chytrá logika 
    vyhodnotí konflikty a ponechá původní hodnotu, aby se data nepřepsala.
    """
    base_df = base_df.copy()
    other_df = other_df.copy()

    base_df["Pos_m"] = normalize_pos_m(base_df["Pos_m"])
    other_df["Pos_m"] = normalize_pos_m(other_df["Pos_m"])

    # Kontrola kvality klíče (Pos_m nesmí chybět)
    if base_df["Pos_m"].isna().any():
        print(f"VAROVÁNÍ: před sloučením tabulky {table_index} obsahuje výsledná tabulka prázdné/neplatné Pos_m.")
    if other_df["Pos_m"].isna().any():
        print(f"VAROVÁNÍ: tabulka {table_index} obsahuje prázdné/neplatné Pos_m.")

    # Defenzivní kontrola: V jedné tabulce nesmí být dva záznamy pro stejný metr trati
    if base_df["Pos_m"].duplicated().any():
        count = int(base_df["Pos_m"].duplicated().sum())
        raise ValueError(f"Výsledná tabulka před merge obsahuje {count} duplicitních hodnot Pos_m.")

    if other_df["Pos_m"].duplicated().any():
        count = int(other_df["Pos_m"].duplicated().sum())
        raise ValueError(f"Vstupní tabulka {table_index} obsahuje {count} duplicitních hodnot Pos_m.")

    # Identifikace a řešení překryvů ve sloupcích
    common_cols = [col for col in other_df.columns if col in base_df.columns and col != "Pos_m"]

    for col in common_cols:
        incoming = other_df[["Pos_m", col]].rename(columns={col: "__incoming_value__"})
        tmp = pd.merge(base_df[["Pos_m", col]], incoming, on="Pos_m", how="outer")
        both_present = (tmp[col].notna() & tmp["__incoming_value__"].notna())

        if both_present.any():
            left = tmp.loc[both_present, col]
            right = tmp.loc[both_present, "__incoming_value__"]
            try:
                different = ~np.isclose(pd.to_numeric(left), pd.to_numeric(right), equal_nan=True)
            except Exception:
                different = (left.astype(str).to_numpy() != right.astype(str).to_numpy())

            if np.any(different):
                n_diff = int(np.sum(different))
                print(f"VAROVÁNÍ: sloupec '{col}' se v tabulce {table_index} liší v {n_diff} společných řádcích. Ponechávám původní hodnotu.")

    new_cols = [col for col in other_df.columns if col not in common_cols]
    other_new = other_df[new_cols]

    # Vlastní spojení dat (Outer join - zachováme všechna staničení z obou tabulek)
    base_df = pd.merge(base_df, other_new, on="Pos_m", how="outer", validate="one_to_one")

    # Doplnění chybějících hodnot ze společných sloupců
    for col in common_cols:
        incoming = other_df[["Pos_m", col]].rename(columns={col: "__incoming_value__"})
        base_df = pd.merge(base_df, incoming, on="Pos_m", how="left", validate="one_to_one")
        base_df[col] = base_df[col].combine_first(base_df["__incoming_value__"])
        base_df.drop(columns=["__incoming_value__"], inplace=True)

    return base_df


# ============================================
# 1) NAČTENÍ VŠECH VSTUPŮ
# ============================================
# Widget může přijímat více tabulek z různých směrů. Tento blok posbírá 
# všechny dostupné datové proudy (in_data, in_others, in_datas).
found_dfs = []

if "in_data" in locals() and in_data is not None:
    d = to_df(in_data)
    if d is not None: found_dfs.append(d)

if "in_others" in locals() and in_others:
    for item in in_others:
        d = to_df(item)
        if d is not None: found_dfs.append(d)

if "in_datas" in locals() and in_datas:
    for item in in_datas:
        d = to_df(item)
        if d is not None: found_dfs.append(d)


# ============================================
# 2) KONTROLA VSTUPŮ A 3) SLOUČENÍ
# ============================================
if not found_dfs:
    print("!!! CHYBA: Skript nevidí žádná data. Zkontroluj propojení do Python Script widgetu.")
    out_data = None
else:
    print(f"Nalezeno {len(found_dfs)} tabulek. Spojuji...")
    
    # První tabulku bereme jako základ
    final_df = found_dfs[0].copy()

    # Postupně k ní nabalujeme všechny ostatní tabulky
    for i in range(1, len(found_dfs)):
        other_df = found_dfs[i].copy()
        table_number = i + 1

        if "Pos_m" in final_df.columns and "Pos_m" in other_df.columns:
            final_df = merge_by_pos(final_df, other_df, table_number)
        else:
            # Záměrně nepoužíváme prosté spojení řádků (concat), protože 
            # by se rozhodila vazba dat na fyzickou polohu trati!
            raise ValueError(
                f"Tabulku {table_number} nelze bezpečně připojit, protože neobsahuje Pos_m. "
                "Concat podle indexu záměrně nepoužívám, protože by mohl nesprávně přiřadit řádky."
            )

    # ============================================
    # 4) ČIŠTĚNÍ DUPLICIT A 5) KONTROLA POS_M
    # ============================================
    # Odstranění technických zbytků názvů sloupců (např. "sloupec (1)", "sloupec.1")
    final_df = final_df.loc[:, ~final_df.columns.str.contains(r"\(\d+\)$|\.\d+$", regex=True)]
    final_df = final_df.loc[:, ~final_df.columns.duplicated()]

    # Závěrečná validace klíčového sloupce (staničení)
    if "Pos_m" not in final_df.columns:
        raise ValueError("Po sloučení chybí Pos_m.")
    final_df["Pos_m"] = normalize_pos_m(final_df["Pos_m"])
    if final_df["Pos_m"].isna().any() or final_df["Pos_m"].duplicated().any():
        raise ValueError("Kritická chyba: Po sloučení obsahuje Pos_m duplicity nebo prázdné hodnoty.")

    final_df = final_df.sort_values("Pos_m").reset_index(drop=True)

    # ============================================
    # 6) KONTROLA CÍLOVÉ PROMĚNNÉ (Y_OK)
    # ============================================
    # Ověření, že tabulka obsahuje to nejdůležitější – výsledek, který se má ML model učit.
    if "Y_OK" not in final_df.columns:
        raise ValueError("Cílová proměnná Y_OK po sloučení chybí.")
    
    y_numeric = pd.to_numeric(final_df["Y_OK"], errors="coerce")
    if y_numeric.isna().any() or not set(np.unique(y_numeric.dropna())).issubset({0.0, 1.0}):
        raise ValueError("Y_OK obsahuje neplatné hodnoty. Očekávány jsou pouze 0 a 1.")
    final_df["Y_OK"] = y_numeric.astype(int)

    # ============================================
    # 7) A 8) ROZDĚLENÍ SLOUPCŮ A OCHRANA PŘED DATA LEAKAGE
    # ============================================
    # Rozdělujeme sloupce na metadata (popisky) a features (atributy pro ML model)
    meta_candidates = {"Pos_m", "stan [km]_G1", "stan [km]_G2", "stan [km]_G3", "SyncPos_D1", "SyncPos_D2"}
    ignore_candidates = {"Selected", "Selected (1)", "ValueOfPosun", "ValueOfZved", "IF_flag", "IF_score"}

    meta_names = [c for c in final_df.columns if c in meta_candidates]
    
    # ZDE SE DĚJE KOUZLO OCHRANY DAT:
    attr_names = [
        c for c in final_df.columns
        if c not in meta_candidates
        and c not in ignore_candidates
        and c != "Y_OK"
        # STRIKTNÍ OCHRANA PŘED DATA LEAKAGE: 
        # Cokoliv z fáze G4 (budoucnost) se nesmí dostat do trénovacích dat (minulosti).
        and "G4" not in c
        and pd.api.types.is_numeric_dtype(final_df[c])
    ]

    extra_meta_names = [c for c in final_df.columns if c not in attr_names and c != "Y_OK" and c not in ignore_candidates]
    meta_names = list(dict.fromkeys(meta_names + extra_meta_names))

    # Pojistka: Pokud filtr selhal a G4 prošlo, ihned zastav výpočet.
    leaked_cols = [c for c in attr_names if "G4" in c]
    if leaked_cols:
        raise ValueError(f"DETEKOVÁN MOŽNÝ ÚNIK DAT (Data Leakage): {leaked_cols}")

    # ============================================
    # 9) EXPORT DO ORANGE TABLE
    # ============================================
    # Zkompletování bezpečné, čisté a zkontrolované tabulky pro trénink AI.
    attributes = [Orange.data.ContinuousVariable(c) for c in attr_names]
    class_var = Orange.data.DiscreteVariable("Y_OK", values=["0", "1"])
    metas = [Orange.data.StringVariable(c) for c in meta_names]

    domain = Orange.data.Domain(attributes, class_vars=[class_var], metas=metas)
    
    X = final_df[attr_names].to_numpy(dtype=float)
    Y = final_df["Y_OK"].to_numpy(dtype=int)
    M = final_df[meta_names].fillna("").astype(str).to_numpy() if meta_names else None

    out_data = Orange.data.Table(domain, X, Y, metas=M)

    # ============================================
    # 10) LOGOVÁNÍ VÝSLEDKŮ (Terminálový výpis)
    # ============================================
    print("\n============================================")
    print("ÚSPĚCH - Tabulky úspěšně spojeny a validovány")
    print("============================================")
    print(f"Sloučeno tabulek: {len(found_dfs)}")
    print(f"Počet řádků (metrů trati): {len(final_df)}")
    print(f"Počet feature sloupců (prediktorů): {len(attr_names)}")
    print(f"Počet meta sloupců (doplňkových informací): {len(meta_names)}\n")
    print("✓ Y_OK převzato beze změny.")
    print("✓ OCHRANA AKTIVNÍ: G4 data byla úspěšně vyřazena z prediktorů.\n")
    print("Rozložení Y_OK (0 = Nevyhovuje, 1 = Vyhovuje):")
    print(final_df["Y_OK"].value_counts(dropna=False).sort_index())