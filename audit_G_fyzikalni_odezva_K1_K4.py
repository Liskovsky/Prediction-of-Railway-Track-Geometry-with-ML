"""Audit geometrické odezvy na K1–K4 bez úprav Y_OK.

Vyžaduje ve složce K1.tab..K4.tab a Merched_Analyza_K1.xlsx..K4.xlsx.
Instalace: python -m pip install pandas numpy openpyxl
Nastav SLOZKA. Spusť ve VS Code (nikoli v Orange).

POZOR: Kontrola znamének, nikoli automatické potvrzení jejich fyzikálního významu.
Závěry o provedeném zásahu je potřeba ověřit v dokumentaci stroje.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')  # ZMĚŇ
PRAH_PRESNOSTI_MM = 3.0    # pracovní referenční mez přesnosti stroje, nikoli Y_OK
MIN_KOREKCE_PRO_PCT = 3.0


def nacti_tab(p):
    d = pd.read_csv(p, sep='\t', skiprows=[1, 2], low_memory=False)
    cols = ['Pos_m', 'Y_OK', 'Rz_D1', 'Rz_D2', 'Rs_D1', 'Rs_D2',
            'UpravenyPosun_D1', 'UpravenyPosun_D2']
    if any(c not in d for c in cols):
        raise ValueError(f'{p.name}: chybí {set(cols)-set(d.columns)}')
    d = d[cols].copy()
    for c in cols: d[c] = pd.to_numeric(d[c], errors='coerce')
    if d.Pos_m.isna().any() or d.Pos_m.duplicated().any():
        raise ValueError(f'{p.name}: neplatné nebo duplicitní Pos_m')
    return d


def nacti_list(p, sheet, cols):
    d = pd.read_excel(p, sheet_name=sheet, usecols=['Pos_m', *cols], engine='openpyxl')
    for c in d.columns: d[c] = pd.to_numeric(d[c], errors='coerce')
    if d.Pos_m.isna().any() or d.Pos_m.duplicated().any():
        raise ValueError(f'{p.name}/{sheet}: neplatné či duplicitní Pos_m')
    return d


def nacist_kolej(k):
    tab = SLOZKA / f'{k}.tab'
    excel = SLOZKA / f'Merched_Analyza_{k}.xlsx'
    if not tab.exists() or not excel.exists():
        raise FileNotFoundError(f'{k}: potřebuju {tab.name} a {excel.name} ve složce {SLOZKA}')
    a = nacti_tab(tab)
    xs = [
        nacti_list(excel, 'G1_vs_D1', ['zdvih [mm]_G1','posun [mm]_G1','LiftRight_D1']),
        nacti_list(excel, 'G2_vs_D2', ['zdvih [mm]_G2','posun [mm]_G2','LiftRight_D2']),
        nacti_list(excel, 'G3_final', ['zdvih [mm]_G3','posun [mm]_G3']),
    ]
    for x in xs:
        if set(x.Pos_m) != set(a.Pos_m):
            raise ValueError(f'{k}: polohy v TAB/Excelu se liší; bez spárování nelze pokračovat')
        a = a.merge(x, on='Pos_m', how='left', validate='one_to_one')
    return a


def pridej_srovnani(k, a, slozka, zasah, vstup, vystup, povel, puvodni):
    pre = a[vstup].astype(float)
    post = a[vystup].astype(float)
    cmd = a[povel].astype(float)
    # Konvence A: kladná korekce snižuje kladnou odchylku vůči projektové nule
    change_a = pre - post
    # Konvence B: kladná korekce zvyšuje hodnotu měřené souřadnice
    change_b = post - pre
    err_a = cmd - change_a
    err_b = cmd - change_b
    valid = pre.notna() & post.notna() & cmd.notna()
    d = pd.DataFrame({
       'kolej':k, 'Pos_m':a.Pos_m, 'Y_OK':a.Y_OK,
       'slozka':slozka, 'zasah':zasah,
       'G_pred_mm':pre, 'G_po_mm':post,
       'povel_nebo_aplikace_mm':cmd,
       'zmena_A_Gpred_minus_Gpo_mm':change_a,
       'zmena_B_Gpo_minus_Gpred_mm':change_b,
       'rozdil_A_mm':err_a, 'rozdil_B_mm':err_b,
       'abs_rozdil_A_mm':err_a.abs(), 'abs_rozdil_B_mm':err_b.abs(),
       'uvnitr_3mm_A':err_a.abs()<=PRAH_PRESNOSTI_MM,
       'uvnitr_3mm_B':err_b.abs()<=PRAH_PRESNOSTI_MM,
       'po_blize_k_projektove_nule':post.abs()<pre.abs(),
       'abs_Gpred_mm':pre.abs(), 'abs_Gpo_mm':post.abs(),
       'puvodni_reziduum_pct':pd.to_numeric(a[puvodni], errors='coerce'),
       'korekce_abs_pod_3mm':cmd.abs()<MIN_KOREKCE_PRO_PCT,
    })
    d['rel_rozdil_A_pct'] = np.where(cmd.abs()>=MIN_KOREKCE_PRO_PCT,
                          100*err_a/cmd, np.nan)
    d['rel_rozdil_B_pct'] = np.where(cmd.abs()>=MIN_KOREKCE_PRO_PCT,
                          100*err_b/cmd, np.nan)
    d = d.loc[valid].copy()
    # Výběr orientace pouze diagnosticky podle níže uvedených souhrnů;
    # fyzikální znaménka musí potvrdit obsluha stroje, ne výběr podle MAE.
    s = dict(kolej=k, slozka=slozka, zasah=zasah, n=len(d),
        rizikovych=int((d.Y_OK==0).sum()),
        median_abs_povelu_mm=round(cmd[valid].abs().median(),3),
        median_abs_G_pred_mm=round(pre[valid].abs().median(),3),
        median_abs_G_po_mm=round(post[valid].abs().median(),3),
        podil_priblizeni_k_nule_pct=round(100*d.po_blize_k_projektove_nule.mean(),2),
        MAE_A_mm=round(d.abs_rozdil_A_mm.mean(),3),
        MAE_B_mm=round(d.abs_rozdil_B_mm.mean(),3),
        median_abs_chyby_A_mm=round(d.abs_rozdil_A_mm.median(),3),
        median_abs_chyby_B_mm=round(d.abs_rozdil_B_mm.median(),3),
        podil_do_3mm_A_pct=round(100*d.uvnitr_3mm_A.mean(),2),
        podil_do_3mm_B_pct=round(100*d.uvnitr_3mm_B.mean(),2),
        korekce_mensi_3mm=int(d.korekce_abs_pod_3mm.sum()),
        puvodni_reziduum_abs_nad_100=int((d.puvodni_reziduum_pct.abs()>100).sum()),
    )
    return d, s


def main():
    vse=[]; souhrny=[]
    for k in ['K1','K2','K3','K4']:
        a=nacist_kolej(k)
        print(f'{k}: načteno {len(a)} segmentů')
        specs=[
            ('zdvih','D1','zdvih [mm]_G1','zdvih [mm]_G2','LiftRight_D1','Rz_D1'),
            ('zdvih','D2','zdvih [mm]_G2','zdvih [mm]_G3','LiftRight_D2','Rz_D2'),
            ('smer','D1','posun [mm]_G1','posun [mm]_G2','UpravenyPosun_D1','Rs_D1'),
            ('smer','D2','posun [mm]_G2','posun [mm]_G3','UpravenyPosun_D2','Rs_D2'),
        ]
        for spec in specs:
            detail, s = pridej_srovnani(k,a,*spec)
            vse.append(detail); souhrny.append(s)
            print(f'  {s["slozka"]} {s["zasah"]}: '
                  f'MAE A={s["MAE_A_mm"]:.2f}, B={s["MAE_B_mm"]:.2f} mm; '
                  f'do ±3 mm A={s["podil_do_3mm_A_pct"]} %, B={s["podil_do_3mm_B_pct"]} %')
    detail = pd.concat(vse, ignore_index=True)
    souhrn = pd.DataFrame(souhrny)
    p1=SLOZKA/'G_kontrola_znamek_a_odezvy_souhrn.csv'
    p2=SLOZKA/'G_kontrola_znamek_a_odezvy_segmenty.csv'
    souhrn.to_csv(p1,index=False,sep=';',decimal=',',encoding='utf-8-sig')
    detail.to_csv(p2,index=False,sep=';',decimal=',',encoding='utf-8-sig')
    print('\nUloženo:',p1,'\nUloženo:',p2)
    print('POZOR: Nižší MAE samo neprokazuje správnou orientaci znamének ani to,')
    print('že údaj stroje představuje skutečně realizovaný, a ne nastavený zásah.')

if __name__=='__main__':
    main()
