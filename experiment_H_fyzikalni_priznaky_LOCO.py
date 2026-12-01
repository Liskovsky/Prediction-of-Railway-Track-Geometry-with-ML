"""Experiment H: puvodni klasifikace versus fyzikalne interpretovatelne priznaky.

Spusteni: python experiment_H_fyzikalni_priznaky_LOCO.py
Zavislosti: numpy pandas openpyxl scikit-learn

Soubory v SLOZKA: K1.tab az K4.tab (PRED Isolation Forest),
  Merched_Analyza_K1.xlsx az Merched_Analyza_K4.xlsx.

DULEZITE: diagnostika predpoklada konvenci G_pred - G_po (podporenou auditem G).
Zaznam stroje muze byt povel, nikoliv skutecne realizovany pohyb.
Nove priznaky NEZASAHUJI do Y_OK ani technickych toleranci.
"""
from pathlib import Path
import os
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score, recall_score, precision_score, roc_auc_score

SLOZKA=(Path(__file__).resolve().parent / 'Experiment_D')  # <-- ZMENIT
KOLEJE=('K1','K2','K3','K4')
SEED=42
TOLERANCE_STROJE_MM=3.0  # pouze pomocny diagnosticky priznak; nepotvrzuje toleranci cile Y_OK


def nacti_tab(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(encoding='utf-8-sig') as h:
        names=h.readline().rstrip('\r\n').split('\t')
        types=h.readline().rstrip('\r\n').split('\t')
        roles=h.readline().rstrip('\r\n').split('\t')
    if not(len(names)==len(types)==len(roles)):
        raise ValueError(f'Chybna hlavicka TAB: {path}')
    d=pd.read_csv(path,sep='\t',skiprows=[1,2],encoding='utf-8-sig',low_memory=False,na_values=['?',''])
    d.columns=names
    for key in ('Pos_m','Y_OK'):
        if key not in d: raise ValueError(f'{path}: chybi {key}')
        d[key]=pd.to_numeric(d[key],errors='coerce')
    if d.Pos_m.isna().any() or d.Pos_m.duplicated().any():
        raise ValueError(f'{path}: duplicitni/chybejici Pos_m')
    if d.Y_OK.isna().any() or not d.Y_OK.isin([0,1]).all():
        raise ValueError(f'{path}: nepripustne Y_OK')
    features=[]
    for col,typ,role in zip(names,types,roles):
        if (typ.strip().lower() in ('continuous','c','numeric')
                and role.strip().lower() not in ('class','target','meta','m','ignore')
                and not any(p in col for p in ('G4','Y_OK','Pos','stan','Selected','IF_'))
                and 'zdvih [mm]' not in col and 'posun [mm]' not in col):
            features.append(col)
            d[col]=pd.to_numeric(d[col],errors='coerce')
    return d,features


def nacti_excel(path):
    if not path.is_file(): raise FileNotFoundError(path)
    sheets={
      'G1_vs_D1':['Pos_m','zdvih [mm]_G1','posun [mm]_G1','LiftRight_D1'],
      'G2_vs_D2':['Pos_m','zdvih [mm]_G2','posun [mm]_G2','LiftRight_D2'],
      'G3_final':['Pos_m','zdvih [mm]_G3','posun [mm]_G3'],
    }
    result=None
    for name,cols in sheets.items():
        df=pd.read_excel(path,sheet_name=name,usecols=cols,engine='openpyxl')
        for c in cols: df[c]=pd.to_numeric(df[c],errors='coerce')
        if df.Pos_m.isna().any() or df.Pos_m.duplicated().any():
            raise ValueError(f'{path}/{name}: duplicitni ci chybejici Pos_m')
        result=df if result is None else result.merge(df,on='Pos_m',how='inner',validate='one_to_one')
    return result


def diagnostika(d):
    # G1/G2/G3 jsou GEODETICKE ODCHYLKY OD PROJEKTU (nikoliv dosazeny pohyb stroje).
    # Ve smeru pouzijeme UpravenyPosun, stejny jako v puvodnich reziduich.
    z1,z2,z3=(d[f'zdvih [mm]_G{i}'].to_numpy(float) for i in (1,2,3))
    s1,s2,s3=(d[f'posun [mm]_G{i}'].to_numpy(float) for i in (1,2,3))
    cmds={'z_D1':d.LiftRight_D1.to_numpy(float), 'z_D2':d.LiftRight_D2.to_numpy(float),
          's_D1':d.UpravenyPosun_D1.to_numpy(float), 's_D2':d.UpravenyPosun_D2.to_numpy(float)}
    actual={'z_D1':z1-z2,'z_D2':z2-z3,'s_D1':s1-s2,'s_D2':s2-s3}
    extra={}
    for k in cmds:
        err=cmds[k]-actual[k]
        extra['H_E_'+k+'_mm']=err
        extra['H_absE_'+k+'_mm']=np.abs(err)
        extra['H_absPovel_'+k+'_mm']=np.abs(cmds[k])
        extra['H_malaKorekce_'+k]=(np.abs(cmds[k])<TOLERANCE_STROJE_MM).astype(float)
        # Pri chybějicich hodnotach je indikator rovnez NaN, neni to dukaz shody.
        extra['H_do3mm_'+k]=np.where(np.isfinite(err),(np.abs(err)<=TOLERANCE_STROJE_MM).astype(float),np.nan)
    extra['H_G3_abs_z_mm']=np.abs(z3)
    extra['H_G3_abs_s_mm']=np.abs(s3)
    extra['H_DeltaE_z_mm']=extra['H_E_z_D2_mm']-extra['H_E_z_D1_mm']
    extra['H_DeltaE_s_mm']=extra['H_E_s_D2_mm']-extra['H_E_s_D1_mm']
    extra['H_DeltaAbsE_z_mm']=extra['H_absE_z_D2_mm']-extra['H_absE_z_D1_mm']
    extra['H_DeltaAbsE_s_mm']=extra['H_absE_s_D2_mm']-extra['H_absE_s_D1_mm']
    return pd.DataFrame(extra,index=d.index)


def load_all():
    raw={}; common=[]
    for k in KOLEJE:
        tab,feats=nacti_tab(SLOZKA/f'{k}.tab')
        xlsx=nacti_excel(SLOZKA/f'Merched_Analyza_{k}.xlsx')
        if set(tab.Pos_m)!=set(xlsx.Pos_m):
            raise ValueError(f'{k}: rozdilne mnoziny poloh TAB vs XLSX; nepokracuji')
        merged=tab.merge(xlsx,on='Pos_m',how='left',validate='one_to_one')
        if len(merged)!=len(tab): raise ValueError(f'{k}: nesouhlasi pocet segmentu')
        for must in ('UpravenyPosun_D1','UpravenyPosun_D2'):
            if must not in merged: raise ValueError(f'{k}: chybi {must}')
        extras=diagnostika(merged)
        raw[k]=(merged,extras)
        common.append(set(feats))
        print(f'{k}: {len(merged)} segmentu, rizikovych {(merged.Y_OK==0).sum()}, diagnosticke priznaky {len(extras.columns)}',flush=True)
    cols=sorted(set.intersection(*common))
    if len(cols)<20: raise ValueError(f'Necekane malo puvodnich atributu ({len(cols)}), zkontroluj soubory')
    print(f'Spolecnych puvodnich atributu: {len(cols)} + IF_score',flush=True)
    return raw,cols


def imputuj(train,test):
    # median pouze z trenovacich dat
    with np.errstate(all='ignore'):
        med=np.nanmedian(np.where(np.isfinite(train),train,np.nan),axis=0)
    med=np.where(np.isfinite(med),med,0.)
    return np.where(np.isfinite(train),train,med),np.where(np.isfinite(test),test,med)


def metrics(y,prob):
    pred=(prob>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(MCC=matthews_corrcoef(y,pred),F1_0=f1_score(y,pred,zero_division=0),
      Recall_0=recall_score(y,pred,zero_division=0),Precision_0=precision_score(y,pred,zero_division=0),
      AUC=roc_auc_score(y,prob),TP=int(tp),FN=int(fn),FP=int(fp),TN=int(tn))


def model_new(kind,n_cols):
    if kind=='RF':
        return RandomForestClassifier(n_estimators=200,max_features=min(10,n_cols),
             min_samples_split=10,max_depth=None,random_state=SEED,n_jobs=1)
    return GradientBoostingClassifier(n_estimators=200,learning_rate=.05,max_depth=4,
             min_samples_split=5,subsample=.8,random_state=SEED)


def main():
    raw,cols=load_all()
    matrices={k:raw[k][0][cols].to_numpy(float) for k in KOLEJE}
    extras={k:raw[k][1].to_numpy(float) for k in KOLEJE}
    label={k:(raw[k][0].Y_OK.to_numpy()==0).astype(int) for k in KOLEJE}
    rows=[]
    for held in KOLEJE:
        train=[k for k in KOLEJE if k!=held]
        xt=np.vstack([matrices[k] for k in train]); xv=matrices[held]
        yt=np.concatenate([label[k] for k in train]); yv=label[held]
        xt,xv=imputuj(xt,xv)
        iso=IsolationForest(n_estimators=150,contamination='auto',random_state=SEED,n_jobs=1)
        iso.fit(xt)
        base_t=np.column_stack([xt,iso.decision_function(xt)])
        base_v=np.column_stack([xv,iso.decision_function(xv)])
        e_train=np.vstack([extras[k] for k in train]); e_test=extras[held]
        e_train,e_test=imputuj(e_train,e_test)
        augmented_t=np.column_stack([base_t,e_train]); augmented_v=np.column_stack([base_v,e_test])
        for alg in ('RF','GB'):
            for variant,tr,te in (('puvodni',base_t,base_v),('H_fyzikalni',augmented_t,augmented_v)):
                mdl=model_new(alg,tr.shape[1]); mdl.fit(tr,yt)
                p=mdl.predict_proba(te)[:,list(mdl.classes_).index(1)]
                outcome=dict(test_kolej=held,model=alg,varianta=variant,**metrics(yv,p))
                rows.append(outcome)
                print(f'{held} {alg} {variant}: MCC={outcome["MCC"]:+.3f}, F1_0={outcome["F1_0"]:.3f}, TP={outcome["TP"]}, FP={outcome["FP"]}',flush=True)
    result=pd.DataFrame(rows)
    filename=SLOZKA/'LOCO_H_fyzikalni_odezva_vysledky.csv'
    result.to_csv(filename,sep=';',decimal=',',encoding='utf-8-sig',index=False)
    print('ULOZENO:',filename,flush=True)
    # Kontrolni metainformace - neprezentovat jako z nezavisle overeneho experimentu.
    desc=pd.DataFrame([{'priznak':c,'popis':'Dopocitany pouze z G1,G2,G3,D1,D2; bez G4 a Y_OK'}
                       for c in raw['K1'][1].columns])
    path=SLOZKA/'LOCO_H_seznam_priznaku.csv'
    desc.to_csv(path,sep=';',encoding='utf-8-sig',index=False)
    print('ULOZENO:',path,flush=True)

if __name__=='__main__': main()
