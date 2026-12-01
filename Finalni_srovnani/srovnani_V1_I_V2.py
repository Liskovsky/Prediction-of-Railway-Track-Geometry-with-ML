#!/usr/bin/env python3
"""Kontrolovane srovnani V1, varianty I a V2 (LOCO 3+1).

Umisteni: Diplomka_skripty_experimentu/Finalni_srovnani/srovnani_V1_I_V2.py
Spusteni: python Finalni_srovnani/srovnani_V1_I_V2.py
Nebo: python srovnani_V1_I_V2.py --root /cesta/k/archivu

Zamerne opakovane pouziva FUNKCE z originalniho experimentu I:
  nacti_tab, nacti_excel, diagnostika, imputuj + IsolationForest, model_new, metrics.
Proto jsou konfigurace a pravidla V1/I totozne s puvodnim pokusem.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn

ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=ROOT,
                    help='Adresar s experiment_I_nahrada_rezidui_LOCO.py a Experiment_D/')
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'vystupy')
args=parser.parse_args()
root=args.root.resolve()
sys.path.insert(0,str(root))
import experiment_I_nahrada_rezidui_LOCO as I
I.SLOZKA=root/'Experiment_D'

SLOZKY=('K1','K2','K3','K4')
V2_REL=tuple(f'V2_Erel_{k}_pct' for k in ('z_D1','z_D2','s_D1','s_D2'))
V2_FEATURES=tuple(
    c for k in ('z_D1','z_D2','s_D1','s_D2')
    for c in (f'V2_E_{k}_mm',f'V2_absE_{k}_mm',f'V2_povel_{k}_abs_mm',
              f'V2_Erel_{k}_pct',f'V2_mala_korekce_{k}')
) + ('V2_G3_abs_z_mm','V2_G3_abs_s_mm','V2_DeltaAbsE_z_mm','V2_DeltaAbsE_s_mm')

# Kontrola shody mezivarianty I s odpovidajicimi 20 sloupci V2.
def i_to_v2(name):
    if name.startswith('H_E_'):return name.replace('H_E_', 'V2_E_',1)
    if name.startswith('H_absE_'):return name.replace('H_absE_', 'V2_absE_',1)
    if name.startswith('H_absPovel_'):
        return name.replace('H_absPovel_','V2_povel_',1).replace('_mm','_abs_mm')
    if name.startswith('H_malaKorekce_'):return name.replace('H_malaKorekce_','V2_mala_korekce_',1)
    return name.replace('H_', 'V2_', 1)


def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


raw,original=I.load_all()
keep=[c for c in original if c not in I.ODSTRANIT]
assert len(original)==44 and len(keep)==38 and len(I.NOVE)==20 and len(V2_FEATURES)==24
assert len(V2_REL)==4 and set(V2_REL).issubset(V2_FEATURES)

v2={}
for track in SLOZKY:
    p=I.SLOZKA/'V2_export'/f'{track}_v2.tab'
    if not p.is_file():raise FileNotFoundError(p)
    d=pd.read_csv(p,sep='\t',skiprows=[1,2],na_values=['?',''],encoding='utf-8-sig')
    src,extra=raw[track]
    if len(d)!=len(src) or not np.array_equal(pd.to_numeric(d.Pos_m).to_numpy(float),src.Pos_m.to_numpy(float)):
        raise ValueError(f'{track}: odlisne segmenty mezi V1 a V2')
    if not np.array_equal(d.Y_OK.to_numpy(int),src.Y_OK.to_numpy(int)):
        raise ValueError(f'{track}: ruzne cilove stitky Y_OK')
    if not set(V2_FEATURES).issubset(d.columns):
        raise ValueError(f'{track}: chybi nove V2 sloupce')
    for c in keep:
        if c not in d:raise ValueError(f'{track}: V2 ztratila {c}')
        a=src[c].to_numpy(float); b=d[c].to_numpy(float)
        if not np.allclose(a,b,atol=1e-7,rtol=1e-9,equal_nan=True):
            raise ValueError(f'{track}: zmena zachovaneho atributu {c}')
    # Potvrdime, ze varianta I opravdu odpovida V2 bez 4 relativnich nesouladu.
    for c in I.NOVE:
        dest=i_to_v2(c)
        if dest not in d:raise ValueError(f'Neznamy pribuzny V2 atribut: {c} -> {dest}')
        if not np.allclose(extra[c].to_numpy(float),d[dest].to_numpy(float),
                           atol=1e-7,rtol=1e-9,equal_nan=True):
            raise ValueError(f'{track}: mezivarianta I se lisi od V2 v atributu {dest}')
    v2[track]=d

out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
all_features={
    'V1':original,
    'I':keep+list(I.NOVE),
    'V2':keep+list(V2_FEATURES),
}
assert list(map(lambda x:len(x)+1,all_features.values()))==[45,59,63]
pd.DataFrame([{'varianta':v,'poradi':j,'priznak':c}
              for v,cols in all_features.items() for j,c in enumerate(cols,1)]).to_csv(
              out/'seznam_priznaku.csv',index=False)

rows=[];pred_rows=[]
for held in SLOZKY:
    train_tracks=[k for k in SLOZKY if k!=held]
    y_train=np.concatenate([(raw[k][0].Y_OK.to_numpy()==0).astype(int) for k in train_tracks])
    y_test=(raw[held][0].Y_OK.to_numpy()==0).astype(int)
    for variant,feats in all_features.items():
        if variant=='V1':
            tr=np.vstack([raw[k][0][original].to_numpy(float) for k in train_tracks])
            te=raw[held][0][original].to_numpy(float)
        elif variant=='I':
            tr=np.vstack([np.column_stack((raw[k][0][keep].to_numpy(float),
                raw[k][1][list(I.NOVE)].to_numpy(float))) for k in train_tracks])
            te=np.column_stack((raw[held][0][keep].to_numpy(float),
                raw[held][1][list(I.NOVE)].to_numpy(float)))
        else:
            tr=np.vstack([np.column_stack((raw[k][0][keep].to_numpy(float),
                v2[k][list(V2_FEATURES)].to_numpy(float))) for k in train_tracks])
            te=np.column_stack((raw[held][0][keep].to_numpy(float),
                v2[held][list(V2_FEATURES)].to_numpy(float)))
        train_x,test_x=I.pridej_if_pro_varianty(tr,te)
        for alg in ('RF','GB'):
            clf=I.model_new(alg,train_x.shape[1]);clf.fit(train_x,y_train)
            prob=clf.predict_proba(test_x)[:,list(clf.classes_).index(1)]
            met=I.metrics(y_test,prob)
            tn,fp,fn,tp=met['TN'],met['FP'],met['FN'],met['TP']
            row=dict(test_kolej=held,train_koleje='+'.join(train_tracks),model=alg,
                     varianta=variant,pocet_features=train_x.shape[1],
                     **met,Specificita=tn/(tn+fp))
            rows.append(row)
            print(f'{held} {variant} {alg}: MCC={met["MCC"]:+.3f}, Recall={met["Recall_0"]:.3f}, TP={tp}, FP={fp}',flush=True)
            pred_rows.extend(dict(kolej=held,Pos_m=pos,varianta=variant,model=alg,
                 Y_OK=y,pravdepodobnost_rizika=p,riziko_predikovane=int(p>=0.5))
                 for pos,y,p in zip(raw[held][0].Pos_m,raw[held][0].Y_OK,prob))

df=pd.DataFrame(rows)
df.to_csv(out/'metriky_3plus1.csv',index=False,float_format='%.12g')
pd.DataFrame(pred_rows).to_csv(out/'predikce_segmentu.csv',index=False,float_format='%.12g')
df.groupby(['model','varianta'],sort=False)[['MCC','Recall_0','Precision_0','Specificita','AUC']].mean().reset_index().to_csv(
    out/'souhrn_prumerne_metriky.csv',index=False,float_format='%.12g')

# Archivovane 1. kolo experimentu I slouzi jako kontrola navaznosti (nesmi se menit vstupy).
arch=I.SLOZKA/'LOCO_I_nahrada_rezidui_vysledky.csv'
if arch.is_file():
    old=pd.read_csv(arch,sep=';',decimal=',',encoding='utf-8-sig')
    seen=[]
    for _,row in old.iterrows():
        v={'puvodni':'V1','I_nahrada_rezidui':'I'}[row['varianta']]
        match=df[(df.test_kolej==row['test_kolej'])&(df.model==row['model'])&(df.varianta==v)].iloc[0]
        seen.append(dict(kolej=row['test_kolej'],model=row['model'],varianta=v,
                         mcc_archiv=float(row.MCC),mcc_nove=float(match.MCC),
                         rozdil=float(match.MCC-row.MCC)))
    pd.DataFrame(seen).to_csv(out/'kontrola_navaznosti_I.csv',index=False,float_format='%.12g')

inputs=[I.SLOZKA/f'{k}.tab' for k in SLOZKY]
inputs += [I.SLOZKA/'V2_export'/f'{k}_v2.tab' for k in SLOZKY]
inputs += [I.SLOZKA/f'Merched_Analyza_{k}.xlsx' for k in SLOZKY]
inputs += [root/'experiment_I_nahrada_rezidui_LOCO.py']
protocol=dict(typ='Ex-post kontrolovane srovnani LOCO 3+1',
   rizikova_trida='Y_OK=0',rozsah='4 koleje z jedne stavby',
   varianty={'V1':45,'I':59,'V2':63},
   train_only=['medianova imputace','IsolationForest'],
   threshold=0.5, seed=I.SEED,
   RF='n_estimators=200, max_features=min(10,p), min_samples_split=10, max_depth=None',
   GB='n_estimators=200, learning_rate=0.05, max_depth=4, min_samples_split=5, subsample=0.8',
   IF='n_estimators=150, contamination=auto',
   software={'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__},
   sha256={p.relative_to(root).as_posix():sha256(p) for p in inputs},
   omezeni='Jiz pouzite 4 koleje: nejde o nezavisle potvrzeni na nove stavbe.')
(out/'protokol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
print('DOKONCENO:',out,flush=True)
