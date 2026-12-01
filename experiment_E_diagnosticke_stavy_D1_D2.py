"""Experiment E: fyzikalne interpretovatelne rezidualni stavy D1 -> D2.

VSTUP: K1.tab, K2.tab, K3.tab, K4.tab (export Orange pred Isolation Forest).
Neni to predikcni LOCO validace, ale popisna analyza se znamym Y_OK.
Zadna optimalizace podle testovaci koleje; prahy jsou predem zvolene PRACOVNI.

Pozor: Rz/Rs podle metodiky mohou byt 0 pri pozadovane korekci < 3 mm.
Bez originalniho nastaveni korekce NELZE odlisit tuto 0 od skutecne nuly.
Proto nula = NEROZLISITELNA, nikoliv spravna odezva.

Vystupy (CSV se strednikem):
 E_segmenty.csv, E_stavy_souhrn.csv, E_prehled_koleji.csv,
 E_kombinace_stavu.csv, E_reakce_technologie.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')
# Orientacni hranice v PROCENTECH rezidua, nikoli technicke tolerance Y_OK.
HRANICE_REZIDUA = 20.0
# Pracovni prahy zmen nastaveni stroje; nejde o normove limity ani dukaz umyslu obsluhy.
ZVYSENI_SVIRANI_S = 0.10
ZVYSENI_HLOUBKY_MM = 10.0
ZPOMALENI_PODIL = 0.10
MIN_SKUPINA = 20

POVINNE = ['Y_OK', 'Rz_D1', 'Rz_D2', 'Rs_D1', 'Rs_D2', 'PerRz', 'PerRs',
          'SqueezeTime_D1', 'SqueezeTime_D2', 'TampingDepth_D1', 'TampingDepth_D2',
          'Speed_D1', 'Speed_D2']

def nacist(k):
    path = SLOZKA / f'K{k}.tab'
    if not path.exists():
        raise FileNotFoundError(f'Chybi {path}')
    d = pd.read_csv(path, sep='\t', skiprows=[1, 2], encoding='utf-8-sig')
    chybi = [x for x in POVINNE if x not in d.columns]
    if chybi:
        raise ValueError(f'K{k}: chybeji sloupce {chybi}')
    for x in POVINNE:
        d[x] = pd.to_numeric(d[x], errors='coerce')
    if d[POVINNE].isna().any().any():
        raise ValueError(f'K{k}: neplatna nebo chybejici cisla')
    if not set(d.Y_OK.unique()).issubset({0, 1}):
        raise ValueError('Y_OK musi byt 0 nebo 1')
    for skup in ('z','s'):
        znak = 'Rz' if skup == 'z' else 'Rs'
        per = 'PerRz' if skup == 'z' else 'PerRs'
        rozdil = (d[f'{znak}_D2']-d[f'{znak}_D1']-d[per]).abs().max()
        if rozdil > 1e-6:
            raise ValueError(f'K{k}: nesoulad {per}: {rozdil}')
    d.insert(0, 'kolej', f'K{k}')
    d['riziko'] = (d.Y_OK == 0).astype(int)
    return d

def stav_rezidua(s):
    # Kladne reziduum podle vzorce (pozadavek - realizace)/pozadavek
    # znaci NEDOSAŽENÍ korekce za predpokladu fyzikalne smysluplneho znamenka pozadavku.
    # Zaporna hodnota muze znamenat prekroceni nebo opacnou odezvu; neni rozlisitelna.
    return np.select([
        s.abs() < 1e-9,
        s > HRANICE_REZIDUA,
        s < -HRANICE_REZIDUA,
    ], ['NULA_NEURCITA', 'KLADNE_VYSOKE', 'ZAPORNE_VYSOKE'],
       default='BLIZKO_NULE').astype(str)

def prechod(a, b):
    nul = (a.abs() < 1e-9) | (b.abs() < 1e-9)
    zmena = b.abs() - a.abs()
    return np.select([nul, zmena < -HRANICE_REZIDUA,
                      zmena > HRANICE_REZIDUA],
                     ['NEROZLISITELNE_KVULI_NULE', 'ZLEPSENI_MAGNITUDY',
                      'ZHORSENI_MAGNITUDY'],
                     default='BEZ_VYRAZNE_ZMENY').astype(str)

def sumarizace(df, skupiny, nazev):
    v = (df.groupby(skupiny, dropna=False, observed=True)
         .agg(segmentu=('riziko','size'), zavady=('riziko','sum'))
         .reset_index())
    v['podil_zavad_pct'] = (100*v['zavady']/v['segmentu']).round(2)
    v['zavady_celkem_kolej_pct'] = np.nan
    for kol, ids in v.groupby('kolej').groups.items():
        podil = df.loc[df['kolej'].eq(kol), 'riziko'].mean()*100
        v.loc[ids, 'zavady_celkem_kolej_pct'] = round(podil,2)
    v['mala_skupina'] = v.segmentu < MIN_SKUPINA
    v['analyza'] = nazev
    return v

vse = []
for k in range(1,5):
    d = nacist(k)
    for osa, prefix in [('zdvih','Rz'),('smer','Rs')]:
        a, b = d[prefix+'_D1'], d[prefix+'_D2']
        d[f'{osa}_stav_D1'] = stav_rezidua(a)
        d[f'{osa}_stav_D2'] = stav_rezidua(b)
        d[f'{osa}_prechod'] = prechod(a,b)
        d[f'{osa}_zmena_abs_rezidua'] = b.abs()-a.abs()
        d[f'{osa}_kladne_vysoke_pretrvava'] = ((a > HRANICE_REZIDUA) &
                                                 (b > HRANICE_REZIDUA)).astype(int)
        d[f'{osa}_novy_kladny_problem_D2'] = ((a <= HRANICE_REZIDUA) &
                                                 (b > HRANICE_REZIDUA) &
                                                 (a.abs() > 1e-9)).astype(int)
    d['delta_svirani_s'] = d.SqueezeTime_D2 - d.SqueezeTime_D1
    d['delta_hloubka_mm'] = d.TampingDepth_D2 - d.TampingDepth_D1
    rych = d.Speed_D1
    d['zpomalení_rel'] = np.where(rych > 0,
                                 (rych-d.Speed_D2)/rych, np.nan)
    d['prodlouzeni_svirani'] = (d.delta_svirani_s >= ZVYSENI_SVIRANI_S).astype(int)
    d['prohloubeni_podbijeni'] = (d.delta_hloubka_mm >= ZVYSENI_HLOUBKY_MM).astype(int)
    d['zpomalení'] = (d['zpomalení_rel'] >= ZPOMALENI_PODIL).astype(int)
    d['jakakoli_reakce'] = d[['prodlouzeni_svirani','prohloubeni_podbijeni',
                             'zpomalení']].max(axis=1)
    print(f'K{k}: {len(d)} segmentu; Y_OK=0: {d.riziko.sum()} ({d.riziko.mean():.1%})')
    vse.append(d)

df = pd.concat(vse, ignore_index=True)
out = SLOZKA
vyber = ['kolej','Pos_m','Y_OK','riziko','Rz_D1','Rz_D2','Rs_D1','Rs_D2',
         'PerRz','PerRs','zdvih_stav_D1','zdvih_stav_D2','zdvih_prechod',
         'smer_stav_D1','smer_stav_D2','smer_prechod',
         'zdvih_kladne_vysoke_pretrvava','smer_kladne_vysoke_pretrvava',
         'zdvih_novy_kladny_problem_D2','smer_novy_kladny_problem_D2',
         'zdvih_zmena_abs_rezidua','smer_zmena_abs_rezidua',
         'delta_svirani_s','delta_hloubka_mm','zpomalení_rel',
         'prodlouzeni_svirani','prohloubeni_podbijeni','zpomalení','jakakoli_reakce']
vyber = [x for x in vyber if x in df.columns]

prehled = (df.groupby('kolej').agg(segmentu=('riziko','size'),
                                  zavady=('riziko','sum'),
                                  reakce=('jakakoli_reakce','sum')).reset_index())
prehled['podil_zavad_pct'] = (100*prehled.zavady/prehled.segmentu).round(2)
stavy = pd.concat([
    sumarizace(df, ['kolej',f'{osa}_{typ}'], f'{osa}_{typ}')
    for osa in ['zdvih','smer'] for typ in ['stav_D1','stav_D2','prechod']
],ignore_index=True)
kombinace = pd.concat([
    sumarizace(df,['kolej',f'{osa}_stav_D1',f'{osa}_stav_D2'], f'{osa}_D1_D2')
    for osa in ['zdvih','smer']
],ignore_index=True)
reakce = pd.concat([
    sumarizace(df,['kolej',f'{osa}_stav_D1','jakakoli_reakce',f'{osa}_stav_D2'],
                f'{osa}_stav_reakce') for osa in ['zdvih','smer']
],ignore_index=True)
for filename, data in [
    ('E_segmenty.csv', df[vyber]),
    ('E_prehled_koleji.csv', prehled),
    ('E_stavy_souhrn.csv', stavy),
    ('E_kombinace_stavu.csv', kombinace),
    ('E_reakce_technologie.csv', reakce),
]:
    data.to_csv(out / filename, sep=';', decimal=',', index=False,
                encoding='utf-8-sig')
    print(f'Ulozeno: {out / filename}')
print('\nPOZOR: popisna asociace se znamym Y_OK, nikoliv nezavisla predikce.')
print('NULA_NEURCITA: skutecna nula nebo ochranna nula pri male korekci.')
print('D2 zmena technologickych hodnot neznamena prokazany umysl obsluhy.')
