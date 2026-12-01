"""Experiment F: audit jmenovatelu rezidui na 4 kolejich.
Vstupy K1..K4.tab a Merched_Analyza_K1..K4.xlsx ve SLOZKA.
Puvodni Y_OK se nemeni. Zadny model se zde netrenuje.
Python: pip install pandas numpy openpyxl
"""
from builtins import print
from pathlib import Path
import numpy as np
import pandas as pd

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')  # UPRAVIT
HRANICE_MM = 3.0
REZIDUUM_EXTREM = 100.0
TOLERANCE_KONTROLY = 1e-5


def nacti_tab(cesta):
    df = pd.read_csv(cesta, sep="\t", skiprows=[1, 2], low_memory=False)
    if "Pos_m" not in df or "Y_OK" not in df:
        raise ValueError(f"{cesta.name}: chybi Pos_m nebo Y_OK")
    df["Pos_m"] = pd.to_numeric(df["Pos_m"], errors="coerce")
    df["Y_OK"] = pd.to_numeric(df["Y_OK"], errors="coerce")
    if df["Pos_m"].isna().any() or df["Pos_m"].duplicated().any():
        raise ValueError(f"{cesta.name}: neplatne nebo duplicitni Pos_m")
    return df


def nacti_list(cesta, list_name, columns):
    df = pd.read_excel(cesta, sheet_name=list_name, usecols=["Pos_m", *columns], engine="openpyxl")
    df["Pos_m"] = pd.to_numeric(df["Pos_m"], errors="coerce")
    if df["Pos_m"].isna().any() or df["Pos_m"].duplicated().any():
        raise ValueError(f"{cesta.name}/{list_name}: neplatne nebo duplicitni Pos_m")
    return df


def pridej_slozku(k, tab, xlsx):
    g1 = nacti_list(xlsx, "G1_vs_D1", ["LiftRight_D1", "zdvih [mm]_G1", "posun [mm]_G1"])
    g2 = nacti_list(xlsx, "G2_vs_D2", ["LiftRight_D2", "zdvih [mm]_G2", "posun [mm]_G2"])
    g3 = nacti_list(xlsx, "G3_final", ["zdvih [mm]_G3", "posun [mm]_G3"])
    for df in (g1, g2, g3):
        if len(df) != len(tab) or set(df.Pos_m) != set(tab.Pos_m):
            raise ValueError(f"{k}: neshoduji se polohy v Excelu a TAB (vse musi byt 1:1)")
    d = tab.merge(g1, on="Pos_m", how="left", validate="one_to_one")
    d = d.merge(g2, on="Pos_m", how="left", validate="one_to_one")
    d = d.merge(g3, on="Pos_m", how="left", validate="one_to_one")
    d["kolej"] = k
    return d


def rozbor(df, k, typ, zasah, jmeno_jmenovatele, jmeno_nasledujiciho_mereni, jmeno_rezidua):
    j = pd.to_numeric(df[jmeno_jmenovatele], errors="coerce")
    nasled = pd.to_numeric(df[jmeno_nasledujiciho_mereni], errors="coerce")
    r = pd.to_numeric(df[jmeno_rezidua], errors="coerce")
    num = j - nasled
    mala = j.abs() < HRANICE_MM
    vyp = pd.Series(np.where(mala, 0.0, np.where(j.ne(0), num / j * 100, np.nan)), index=df.index)
    valid = j.notna() & nasled.notna() & r.notna()
    chyba = (vyp-r).abs()
    kontrola = valid & (chyba > TOLERANCE_KONTROLY)
    print(f"{k} {typ} {zasah}: {valid.sum()} valid, {mala.sum()} pod 3 mm, "
          f"{(r.abs()>100).sum()} s |R|>100 %, nesoulad vzorce: {kontrola.sum()}")
    detail = pd.DataFrame({
        "kolej":k, "Pos_m":df.Pos_m, "Y_OK":df.Y_OK,
        "slozka":typ, "zasah":zasah,
        "aplikovana_korekce_mm":j,
        "mereni_po_zasahu_mm":nasled,
        "rozdil_korekce_mereni_mm":num,
        "reziduum_puvodni_pct":r,
        "reziduum_rekonstruovane_pct":vyp,
        "odchylka_vypoctu_pct":chyba,
        "korekce_pod_3mm":mala,
        "reziduum_presne_nula":r.abs()<1e-9,
        "extrem_abs_rezidua_nad_100":r.abs()>REZIDUUM_EXTREM,
        "nesouhlas_vzorce":kontrola,
    })
    bins=[-np.inf,3,10,30,60,np.inf]
    labels=["<3 mm", "3 az <10 mm", "10 az <30 mm", "30 az <60 mm", ">=60 mm"]
    # cut s hranicemi zprava=False: <3, [3,10), [10,30), [30,60), >=60
    detail["pasmo_abs_korekce"] = pd.cut(j.abs(), bins=bins, labels=labels, right=False)
    rows=[]
    for pasmo in [*labels, "CELKEM"]:
        m = valid & ((detail.pasmo_abs_korekce == pasmo) if pasmo != "CELKEM" else True)
        x = detail.loc[m]
        n=len(x)
        if not n:
            continue
        zero=x.reziduum_presne_nula
        extreme=x.extrem_abs_rezidua_nad_100
        risk=x.Y_OK.eq(0)
        rows.append(dict(kolej=k, slozka=typ, zasah=zasah, pasmo=pasmo,
                         segmentu=n, rizikovych=int(risk.sum()),
                         podil_rizikovych_pct=round(risk.mean()*100,2),
                         median_abs_korekce_mm=round(x.aplikovana_korekce_mm.abs().median(),3),
                         median_abs_rozdil_mm=round(x.rozdil_korekce_mereni_mm.abs().median(),3),
                         median_abs_rezidua_pct=round(x.reziduum_puvodni_pct.abs().median(),2),
                         reziduum_nula=int(zero.sum()),
                         nulove_reziduum_a_mala_korekce=int((zero & x.korekce_pod_3mm).sum()),
                         nula_pod_3mm_z_toho_riziko=int((zero & x.korekce_pod_3mm & risk).sum()),
                         extrem_nad_100=int(extreme.sum()),
                         extrem_nad_100_pct=round(extreme.mean()*100,2),
                         extrem_nad_100_z_toho_riziko=int((extreme & risk).sum()),
                         nezvalidovano_vzorcem=int(x.nesouhlas_vzorce.sum())))
    return detail, rows


def main():
    vse_detail=[]; vse_souhrn=[]
    for k in ("K1","K2","K3","K4"):
        tab = SLOZKA/f"{k}.tab"
        xlsx = SLOZKA/f"Merched_Analyza_{k}.xlsx"
        for path in (tab,xlsx):
            if not path.is_file():
                raise FileNotFoundError(f"Chybi soubor: {path}")
        df=pridej_slozku(k,nacti_tab(tab),xlsx)
        definice=[
            ("zdvih","D1","LiftRight_D1","zdvih [mm]_G2","Rz_D1"),
            ("zdvih","D2","LiftRight_D2","zdvih [mm]_G3","Rz_D2"),
            ("smer","D1","UpravenyPosun_D1","posun [mm]_G2","Rs_D1"),
            ("smer","D2","UpravenyPosun_D2","posun [mm]_G3","Rs_D2"),
        ]
        for definice_jedna in definice:
            det, souh=rozbor(df,k,*definice_jedna)
            vse_detail.append(det);vse_souhrn.extend(souh)
    souhrn=pd.DataFrame(vse_souhrn)
    detail=pd.concat(vse_detail, ignore_index=True)
    a=SLOZKA/"F_rezidua_pasma_souhrn.csv"
    b=SLOZKA/"F_rezidua_kontrola_segmentu.csv"
    souhrn.to_csv(a,sep=";",decimal=",",index=False,encoding="utf-8-sig")
    detail.to_csv(b,sep=";",decimal=",",index=False,encoding="utf-8-sig")
    print("\nVYSTUP:",a,"\n",b)
    print("Pozor: Rz/Rs jsou pomery aplikovana korekce vs. NASLEDUJICI STAV, "
          "ne nutne skutecna ucinost provedene zmeny.")

if __name__ == "__main__":
    main()
