"""Průzkumná analýza Rz/Rs/PerRz/PerRs na K1–K4 bez trénování modelu.
Nastav SLOZKA na adresář obsahující K1.tab až K4.tab.
AUC je zde DESKRIPTIVNÍ na stejných kolejích, nikoli LOCO validační výsledek.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')
POLOZKY = ['Rz_D1', 'Rz_D2', 'Rs_D1', 'Rs_D2', 'PerRz', 'PerRs']

def otevri_tab(cesta):
    df = pd.read_csv(cesta, sep='\t', skiprows=[1, 2], encoding='utf-8-sig')
    for nazev in POLOZKY + ['Y_OK']:
        if nazev not in df.columns:
            raise ValueError(f'{cesta.name}: chybi sloupec {nazev}')
        df[nazev] = pd.to_numeric(df[nazev], errors='coerce')
    if df[POLOZKY + ['Y_OK']].isna().any().any():
        raise ValueError(f'{cesta.name}: chybejici nebo neciselne hodnoty')
    if not set(df['Y_OK'].unique()).issubset({0, 1}):
        raise ValueError(f'{cesta.name}: Y_OK neni binarni (0/1)')
    return df

vystup = []
kontroly = []
for k in range(1, 5):
    soubor = SLOZKA / f'K{k}.tab'
    if not soubor.exists():
        raise FileNotFoundError(f'Chybi {soubor}')
    df = otevri_tab(soubor)
    y = (df.Y_OK == 0).astype(int)
    kontrola_z = np.max(np.abs(df.Rz_D2 - df.Rz_D1 - df.PerRz))
    kontrola_s = np.max(np.abs(df.Rs_D2 - df.Rs_D1 - df.PerRs))
    kontroly.append({'kolej':f'K{k}', 'max_odchylka_rovnice_PerRz':kontrola_z,
                     'max_odchylka_rovnice_PerRs':kontrola_s,
                     'n':len(df), 'pocet_rizikovych':int(y.sum())})
    print(f'K{k}: {len(df)} segmentu, rizikovych {y.sum()}')
    kandidati = {
        'Rz_D1': df.Rz_D1, 'Rz_D2': df.Rz_D2,
        'Rs_D1': df.Rs_D1, 'Rs_D2':df.Rs_D2,
        'PerRz': df.PerRz, 'PerRs':df.PerRs,
        'abs(PerRz)':df.PerRz.abs(), 'abs(PerRs)':df.PerRs.abs(),
        'abs(Rz_D1)':df.Rz_D1.abs(), 'abs(Rz_D2)':df.Rz_D2.abs(),
        'abs(Rs_D1)':df.Rs_D1.abs(), 'abs(Rs_D2)':df.Rs_D2.abs(),
    }
    for jmeno,hodnoty in kandidati.items():
        for smer,score in [('vysoke',hodnoty), ('nizke',-hodnoty)]:
            horni = score.nlargest(int(np.ceil(.1*len(df)))).index
            m = int(y.loc[horni].sum())
            vystup.append({'kolej':f'K{k}', 'priznak':jmeno, 'smer':smer,
                'auc_rizikove_tridy':roc_auc_score(y,score) if y.nunique()==2 else np.nan,
                'average_precision':average_precision_score(y,score) if y.nunique()==2 else np.nan,
                'rizikovych_top10':m, 'pocet_top10':len(horni),
                'podil_rizikovych_top10':m/len(horni),
                'podil_rizikovych_celkem':y.mean()})

v = pd.DataFrame(vystup)
k = pd.DataFrame(kontroly)
v.to_csv(SLOZKA / 'RESIDUA_pruzkum_K1_K4.csv', index=False, sep=';', decimal=',', encoding='utf-8-sig')
k.to_csv(SLOZKA / 'RESIDUA_kontrola_vypoctu.csv', index=False, sep=';', decimal=',', encoding='utf-8-sig')
print('\nKontrola definic:')
print(k.to_string(index=False))
print('\nPozor: Tato analyza neni nezavisla predikcni validace.\n')
print('Ulozeny RESIDUA_pruzkum_K1_K4.csv a RESIDUA_kontrola_vypoctu.csv')
