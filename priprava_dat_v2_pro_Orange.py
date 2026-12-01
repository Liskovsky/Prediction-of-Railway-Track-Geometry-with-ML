"""Diplomova prace - priprava kontrolovane revize vstupnich priznaku pro Orange.

Pouziti: python priprava_dat_v2_pro_Orange.py
V SLOZKA maji byt K1.tab..K4.tab a Merched_Analyza_K1.xlsx..K4.xlsx.
Volitelne pro overeni jedine koleje: python priprava_dat_v2_pro_Orange.py --koleje K1

NEMENI puvodni soubory. Vystup do SLOZKA / V2_export.
Nevypocitava Y_OK z G4, pouze jej BEZE ZMENY prenasi ze zdrojoveho TAB.
V2 nahradi sest puvodnich percentualnich rezidui novymi priznaky fyzikalni odezvy.
Zaznam stroje je zde oznacen 'zaznam', protoze z dat samotnych nelze
urcit, zda jde o skutecne vykonany pohyb nebo povel.
Znaménková konvence G_pred - G_po je pracovni zavěr auditu G.

Zavislosti: pandas numpy openpyxl (pip install pandas numpy openpyxl)
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')  # UPRAVIT
PRAH_MALA_KOREKCE_MM = 3.0
PUVODNI_REZIDUA = ('Rz_D1','Rz_D2','Rs_D1','Rs_D2','PerRz','PerRs')
EXCEL_LISTY = {
    'G1_vs_D1': ['Pos_m','zdvih [mm]_G1','posun [mm]_G1','LiftRight_D1'],
    'G2_vs_D2': ['Pos_m','zdvih [mm]_G2','posun [mm]_G2','LiftRight_D2'],
    'G3_final': ['Pos_m','zdvih [mm]_G3','posun [mm]_G3'],
}

def nacti_orange_tab(cesta):
    with cesta.open('r', encoding='utf-8-sig') as f:
        hlavicka = [f.readline().rstrip('\r\n').split('\t') for _ in range(3)]
    nazvy, typy, role = hlavicka
    if not (len(nazvy)==len(typy)==len(role)):
        raise ValueError(f'{cesta}: spatna triradkova hlavicka Orange')
    if len(set(nazvy)) != len(nazvy):
        raise ValueError(f'{cesta}: duplicitni nazvy sloupcu')
    d = pd.read_csv(cesta,sep='\t',skiprows=[1,2],encoding='utf-8-sig',na_values=['?',''],low_memory=False)
    d.columns=nazvy
    for k in ('Pos_m','Y_OK',*PUVODNI_REZIDUA,'UpravenyPosun_D1','UpravenyPosun_D2'):
        if k not in d.columns: raise ValueError(f'{cesta}: chybi {k}')
    for k in ('Pos_m','Y_OK'):
        d[k]=pd.to_numeric(d[k],errors='raise')
    if d.Pos_m.isna().any() or d.Pos_m.duplicated().any(): raise ValueError(f'{cesta}: nejednoznacna Pos_m')
    if d.Y_OK.isna().any() or not d.Y_OK.isin([0,1]).all(): raise ValueError(f'{cesta}: Y_OK neni 0/1')
    if role[nazvy.index('Y_OK')].strip().lower() not in ('class','target'):
        raise ValueError(f'{cesta}: Y_OK nema roli class')
    for k in PUVODNI_REZIDUA:
        if role[nazvy.index(k)].strip().lower() in ('class','target','meta','m'):
            raise ValueError(f'{cesta}: {k} neni vstupni atribut')
    return d,nazvy,typy,role

def nacti_excel(cesta):
    spojene=None
    for list, sloupce in EXCEL_LISTY.items():
        tab=pd.read_excel(cesta,sheet_name=list,usecols=sloupce,engine='openpyxl')
        for s in sloupce:
            tab[s]=pd.to_numeric(tab[s],errors='coerce')
        if tab.Pos_m.isna().any() or tab.Pos_m.duplicated().any():
            raise ValueError(f'{cesta}, {list}: nejednoznacna Pos_m')
        spojene=tab if spojene is None else spojene.merge(tab,on='Pos_m',how='inner',validate='one_to_one')
    return spojene

def nove_priznaky(d):
    z={i:d[f'zdvih [mm]_G{i}'].to_numpy(dtype=float) for i in (1,2,3)}
    s={i:d[f'posun [mm]_G{i}'].to_numpy(dtype=float) for i in (1,2,3)}
    povely={
        'z_D1':d.LiftRight_D1.to_numpy(dtype=float),
        'z_D2':d.LiftRight_D2.to_numpy(dtype=float),
        's_D1':pd.to_numeric(d.UpravenyPosun_D1,errors='coerce').to_numpy(dtype=float),
        's_D2':pd.to_numeric(d.UpravenyPosun_D2,errors='coerce').to_numpy(dtype=float),
    }
    zmeny={'z_D1':z[1]-z[2],'z_D2':z[2]-z[3], 's_D1':s[1]-s[2],'s_D2':s[2]-s[3]}
    out={}; kontrola={}
    for k in ('z_D1','z_D2','s_D1','s_D2'):
        p=povely[k]; skut=zmeny[k]; rozdil=p-skut
        mala=np.where(np.isfinite(p),(np.abs(p)<PRAH_MALA_KOREKCE_MM).astype(float),np.nan)
        relativni=np.full(len(p),np.nan)
        platne=np.isfinite(p)&np.isfinite(skut)&(np.abs(p)>=PRAH_MALA_KOREKCE_MM)
        relativni[platne]=100*rozdil[platne]/np.abs(p[platne])
        out[f'V2_E_{k}_mm']=rozdil
        out[f'V2_absE_{k}_mm']=np.abs(rozdil)
        out[f'V2_povel_{k}_abs_mm']=np.abs(p)
        out[f'V2_Erel_{k}_pct']=relativni  # ? pro maly zasah, nikdy ne 0
        out[f'V2_mala_korekce_{k}']=mala
        kontrola[f'zaznam_{k}_mm']=p
        kontrola[f'geodeticka_zmena_{k}_mm']=skut
    out['V2_G3_abs_z_mm']=np.abs(z[3]);out['V2_G3_abs_s_mm']=np.abs(s[3])
    out['V2_DeltaAbsE_z_mm']=out['V2_absE_z_D2_mm']-out['V2_absE_z_D1_mm']
    out['V2_DeltaAbsE_s_mm']=out['V2_absE_s_D2_mm']-out['V2_absE_s_D1_mm']
    return pd.DataFrame(out,index=d.index),pd.DataFrame(kontrola,index=d.index)

def uloz_tab(cesta,d,nazvy,typy,role):
    assert len(d.columns)==len(nazvy)==len(typy)==len(role)
    with cesta.open('w',encoding='utf-8',newline='') as f:
        f.write('\t'.join(nazvy)+'\n')
        f.write('\t'.join(typy)+'\n')
        f.write('\t'.join(role)+'\n')
        d.to_csv(f,sep='\t',index=False,header=False,na_rep='?',float_format='%.12g',lineterminator='\n')

def preved(kolej,cil):
    cesta=SLOZKA/f'{kolej}.tab';excel=SLOZKA/f'Merched_Analyza_{kolej}.xlsx'
    if not cesta.is_file() or not excel.is_file():
        raise FileNotFoundError(f'{kolej}: chybi TAB nebo XLSX v {SLOZKA}')
    puv,nazvy,typy,role=nacti_orange_tab(cesta)
    zdroj=nacti_excel(excel)
    if set(puv.Pos_m)!=set(zdroj.Pos_m):
        raise ValueError(f'{kolej}: Pos_m v TAB a XLSX nesouhlasi, export zastaven')
    spolu=puv.merge(zdroj,on='Pos_m',how='left',validate='one_to_one',sort=False)
    if len(spolu)!=len(puv): raise ValueError(f'{kolej}: zmena poctu radku')
    nove,audit=nove_priznaky(spolu)
    if nove.columns.intersection(nazvy).size: raise ValueError('Kolize novych nazvu se starymi')
    zbytky=[k for k in nazvy if k not in PUVODNI_REZIDUA]
    nazev_v2=zbytky+list(nove.columns)
    typ_v2=[typy[nazvy.index(k)] for k in zbytky]+['continuous']*len(nove.columns)
    role_v2=[role[nazvy.index(k)] for k in zbytky]+['']*len(nove.columns)
    vysledek=pd.concat((puv[zbytky].reset_index(drop=True),nove.reset_index(drop=True)),axis=1)
    # Prikaz typu 'G4' ani Y_OK nevklada do novych vstupnich rysu.
    if not np.array_equal(vysledek['Y_OK'].to_numpy(),puv.Y_OK.to_numpy()):
        raise ValueError(f'{kolej}: doslo ke zmene Y_OK')
    if not np.array_equal(vysledek['Pos_m'].to_numpy(),puv.Pos_m.to_numpy()):
        raise ValueError(f'{kolej}: doslo ke zmene Pos_m')
    cesta_v2=cil/f'{kolej}_v2.tab'
    uloz_tab(cesta_v2,vysledek,nazev_v2,typ_v2,role_v2)
    # Zpetna kontrola: stejny pocet radku, meta, class a nove sloupce v hlavicce.
    znovu, jmena, _ty, _ro = nacti_orange_tab_v2(cesta_v2)
    if len(znovu)!=len(puv) or jmena!=nazev_v2 or not np.array_equal(znovu.Y_OK.to_numpy(),puv.Y_OK.to_numpy()):
        raise RuntimeError(f'{kolej}: zpetna kontrola exportu selhala')
    audit_df=pd.concat((pd.DataFrame({'kolej':kolej,'Pos_m':puv.Pos_m,'Y_OK':puv.Y_OK}),
      puv[list(PUVODNI_REZIDUA)].add_prefix('V1_'),audit,nove),axis=1)
    audit_df.to_csv(cil/f'{kolej}_v2_audit.csv',index=False,sep=';',decimal=',',encoding='utf-8-sig')
    print(f'{kolej}: {len(puv)} useku; puvodni rezidua 6 odebrana, novych rysu {len(nove.columns)}; Y_OK beze zmeny. -> {cesta_v2}',flush=True)
    return {'kolej':kolej,'pocet_useku':len(puv),'rizikovych_Y0':int((puv.Y_OK==0).sum()),
      'odebranych':len(PUVODNI_REZIDUA),'pridanych':len(nove.columns),
      'chybejici_relat_pct':int(nove[[c for c in nove if '_Erel_' in c]].isna().sum().sum()),
      'vystup':str(cesta_v2)}

def nacti_orange_tab_v2(cesta):
    with cesta.open('r',encoding='utf-8-sig') as f:
        names,types,roles=[f.readline().rstrip('\r\n').split('\t') for i in range(3)]
    df=pd.read_csv(cesta,sep='\t',skiprows=[1,2],encoding='utf-8-sig',na_values=['?',''])
    return df,names,types,roles

def main():
    global SLOZKA
    parser=argparse.ArgumentParser()
    parser.add_argument('--slozka',type=Path,default=SLOZKA)
    parser.add_argument('--koleje',nargs='+',choices=['K1','K2','K3','K4'],default=['K1','K2','K3','K4'])
    args=parser.parse_args();SLOZKA=args.slozka
    cil=SLOZKA/'V2_export';cil.mkdir(parents=True,exist_ok=True)
    summary=[preved(k,cil) for k in args.koleje]
    pd.DataFrame(summary).to_csv(cil/'V2_kontrola_exportu.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
    (cil/'V2_metodika.txt').write_text('''V2: Fyzikalni priznakova reprezentace, nikoliv zmena limitu zavady.\n'''
        '''Geodeticka zmena=G_pred-G_po; E=zaznam stroje-geodeticka zmena.\n'''
        '''Erel=100*E/abs(zaznamu) jen pri abs(zaznamu)>=3 mm, jinak chybi (?)\n'''
        '''Zustatkova odchylka po D2: abs(G3) v mm.\n'''
        '''Puvodnich sest rezidui bylo vyrazeno z Orange Features.\n'''
        '''Y_OK a originalni meta sloupce zustaly beze zmeny.\n'''
        '''Konvence a vyznam strojniho zaznamu vyzaduji odbornou kontrolu.\n''',encoding='utf-8')
    print('HOTOVO. Vystupy ve slozce:',cil)

if __name__=='__main__':main()
