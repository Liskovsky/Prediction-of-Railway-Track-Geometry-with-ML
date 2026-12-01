"""Experiment D: ocekavana odezva D1/D2, korektni LOCO 3+1.

Instalace: python -m pip install numpy pandas scikit-learn openpyxl
V jedne slozce ocekava K1.tab..K4.tab a Merched_Analyza_K1.xlsx..K4.xlsx.
NEMENI Y_OK, nevyuziva G4 jako prediktor ani pro trenovani regrese.
Diagnosticka rezidua trenovacich koleji jsou out-of-track (model nevidel kolej).
"""
from pathlib import Path
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score, recall_score, precision_score, roc_auc_score, mean_absolute_error

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')  # ZMEN JEDNOU
KOLEJE = ('K1','K2','K3','K4')
SEED = 42

TECH = ['Cant','Gauge','Twist','LiningLeft','LiningRight','LevelLeft','LevelRight',
        'VerticalLoad','VerticalLoadRight','DGS-Frequency','Qvw','SqueezeTime',
        'TampingDepth','LiftLeft','LiftRight','Speed','FrontOffset']


def ciselne(df, cols, context):
    missing=[c for c in cols if c not in df.columns]
    if missing: raise ValueError(f'{context}: chybeji sloupce {missing}')
    return df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)


def nacti_tab(path):
    with path.open(encoding='utf-8-sig') as f:
        names=f.readline().rstrip('\r\n').split('\t')
        types=f.readline().rstrip('\r\n').split('\t')
        roles=f.readline().rstrip('\r\n').split('\t')
    if not (len(names)==len(types)==len(roles)):
        raise ValueError(f'Poskozena hlavicka Orange souboru {path}')
    data=pd.read_csv(path,sep='\t',skiprows=[1,2],encoding='utf-8-sig',na_values=['?',''],low_memory=False)
    data.columns=names
    if data['Pos_m'].duplicated().any():
        raise ValueError(f'{path}: duplicitni Pos_m')
    yy=pd.to_numeric(data['Y_OK'],errors='coerce')
    if yy.isna().any() or not yy.isin([0,1]).all():
        raise ValueError(f'{path}: nespravne Y_OK')
    feats={}
    for n,t,r in zip(names,types,roles):
        if (t.lower().strip() in ('continuous','c','numeric')
            and r.lower().strip() not in ('class','target','meta','m','ignore')
            and not any(q in n for q in ('G4','Y_OK','Pos','stan','Selected','IF_'))
            and 'zdvih [mm]' not in n and 'posun [mm]' not in n):
            feats[n]=pd.to_numeric(data[n],errors='coerce').to_numpy(float)
    return data,feats,(yy.to_numpy()==0).astype(int)


def nacti_kolej(k):
    p=SLOZKA / f'Merched_Analyza_{k}.xlsx'
    t=SLOZKA / f'{k}.tab'
    for f in (p,t):
        if not f.exists(): raise FileNotFoundError(f'Chybi {f}')
    df,feat,y=nacti_tab(t)
    sheets=pd.read_excel(p,sheet_name=['G1_vs_D1','G2_vs_D2','G3_final'],engine='openpyxl')
    g1,g2,g3=(sheets[n] for n in ['G1_vs_D1','G2_vs_D2','G3_final'])
    for name,s in [('G1',g1),('G2',g2),('G3',g3)]:
        if s['Pos_m'].duplicated().any(): raise ValueError(f'{k} {name}: duplicitni Pos_m')
    # Strict matching by kilometricka poloha (nikoli implicitni poradi radku)
    positions=pd.to_numeric(df['Pos_m']).to_numpy(float)
    vals=[]
    for name,s in [('G1',g1),('G2',g2),('G3',g3)]:
        pos=pd.to_numeric(s['Pos_m'],errors='raise').to_numpy(float)
        if len(pos)!=len(positions) or set(pos)!=set(positions):
            raise ValueError(f'{k} {name}: nesouhlasi polohy Pos_m s tab; zkontroluj synchronizaci')
        indexed=s.set_index('Pos_m')
        aligned=indexed.loc[positions].reset_index()
        vals.append(aligned)
    g1,g2,g3=vals
    x1=ciselne(g1,[f'{n}_G1' for n in ['zdvih [mm]','posun [mm]','L_pás [mm]','P_pás [mm]']]+[f'{n}_D1' for n in TECH],f'{k} D1')
    x2=ciselne(g2,[f'{n}_G2' for n in ['zdvih [mm]','posun [mm]','L_pás [mm]','P_pás [mm]']]+[f'{n}_D2' for n in TECH],f'{k} D2')
    y1=ciselne(g2,['zdvih [mm]_G2','posun [mm]_G2'],f'{k} G2')-ciselne(g1,['zdvih [mm]_G1','posun [mm]_G1'],f'{k} G1')
    y2=ciselne(g3,['zdvih [mm]_G3','posun [mm]_G3'],f'{k} G3')-ciselne(g2,['zdvih [mm]_G2','posun [mm]_G2'],f'{k} G2')
    if not np.isfinite(y1).all() or not np.isfinite(y2).all():
        raise ValueError(f'{k}: chybi hodnota cilove geometricke zmeny G1-G3')
    print(f'{k}: {len(y)} segmentu, rizikovych {int(y.sum())}',flush=True)
    return dict(X1=x1,X2=x2,Y1=y1,Y2=y2,features=feat,y=y,position=positions)


def med_impute(train,test):
    m=np.nanmedian(train,axis=0)
    m=np.where(np.isfinite(m),m,0)
    return np.where(np.isfinite(train),train,m),np.where(np.isfinite(test),test,m)


def reg_pred(source, destination, stage):
    """Uceni regrese na zdrojovych kolejich, predikce na jinych kolejich.
       Dva vystupy: skutecna zmena vysky a smeru (mm)."""
    field='X'+str(stage); target='Y'+str(stage)
    tr=np.vstack([d[field] for d in source]); yy=np.vstack([d[target] for d in source])
    xv=np.vstack([d[field] for d in destination]); tr,xv=med_impute(tr,xv)
    regr=RandomForestRegressor(n_estimators=65,max_depth=8,min_samples_leaf=12,
                               max_features=0.85,random_state=SEED+stage,n_jobs=1)
    regr.fit(tr,yy)
    pred=regr.predict(xv)
    chunks=np.cumsum([0]+[len(d['y']) for d in destination])
    return [pred[chunks[i]:chunks[i+1]] for i in range(len(destination))]


def resid_features(d,pr1,pr2):
    r1=d['Y1']-pr1; r2=d['Y2']-pr2
    a1=np.linalg.norm(r1,axis=1);a2=np.linalg.norm(r2,axis=1)
    # Bez prahu nauceneho z testovaci koleje; znaminko rezidua ponechano.
    return np.column_stack([r1,r2,np.abs(r1),np.abs(r2),a1,a2,a2-a1,
                             np.abs(r2[:,0])-np.abs(r1[:,0]),
                             np.abs(r2[:,1])-np.abs(r1[:,1])])


def hodnot(y,p):
    pred=(p>=0.5).astype(int)  # 1 = riziko v interni reprezentaci
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(MCC=round(matthews_corrcoef(y,pred),4),
                F1_0=round(f1_score(y,pred,zero_division=0),4),
                Recall_0=round(recall_score(y,pred,zero_division=0),4),
                Precision_0=round(precision_score(y,pred,zero_division=0),4),
                AUC=round(roc_auc_score(y,p),4),TP=int(tp),FN=int(fn),FP=int(fp),TN=int(tn))


def main():
    d={k:nacti_kolej(k) for k in KOLEJE}
    cols=sorted(set.intersection(*(set(d[k]['features']) for k in KOLEJE)))
    if not cols: raise ValueError('Zadne spolecne atributy v souborech tab')
    x={k:np.column_stack([d[k]['features'][c] for c in cols]) for k in KOLEJE}
    results=[]; res_summary=[]
    for hold in KOLEJE:
        others=[k for k in KOLEJE if k!=hold]
        print(f'\n=== Test {hold}; trenink {others} ===',flush=True)
        # Cross-fitting: kazda trenovaci kolej dostane predikci z ostatnich DVOU koleji.
        # Zadna tr. kolej nepocita diagnosticke reziduum in-sample.
        residual_train={}
        for k in others:
            src=[d[j] for j in others if j!=k]
            p1=reg_pred(src,[d[k]],1)[0]
            p2=reg_pred(src,[d[k]],2)[0]
            residual_train[k]=resid_features(d[k],p1,p2)
        p1test=reg_pred([d[k] for k in others],[d[hold]],1)[0]
        p2test=reg_pred([d[k] for k in others],[d[hold]],2)[0]
        residual_test=resid_features(d[hold],p1test,p2test)
        for stage,pred in [(1,p1test),(2,p2test)]:
            for axis,name in enumerate(('Z','S')):
                res_summary.append(dict(test=hold,stage=f'D{stage}',axis=name,
                    MAE=round(mean_absolute_error(d[hold][f'Y{stage}'][:,axis],pred[:,axis]),3)))
        rawtr=np.vstack([x[k] for k in others]);rawte=x[hold]
        rawtr,rawte=med_impute(rawtr,rawte)
        iso=IsolationForest(n_estimators=150,contamination='auto',random_state=SEED,n_jobs=1).fit(rawtr)
        btr=np.column_stack([rawtr,iso.decision_function(rawtr)])
        bte=np.column_stack([rawte,iso.decision_function(rawte)])
        exttr=np.vstack([residual_train[k] for k in others]);extte=residual_test
        exttr,extte=med_impute(exttr,extte)
        ytr=np.concatenate([d[k]['y'] for k in others]);yte=d[hold]['y']
        for model_type in ('RF','GB'):
            for version,train,test in [('zakladni',btr,bte),
                    ('ocekavana_odezva',np.column_stack([btr,exttr]),np.column_stack([bte,extte]))]:
                if model_type=='RF':
                    model=RandomForestClassifier(n_estimators=200,max_features=min(10,train.shape[1]),
                        min_samples_split=10,max_depth=None,random_state=SEED,n_jobs=1)
                else:
                    model=GradientBoostingClassifier(n_estimators=200,learning_rate=.05,
                        max_depth=4,min_samples_split=5,subsample=.8,random_state=SEED)
                model.fit(train,ytr)
                p=model.predict_proba(test)[:,list(model.classes_).index(1)]
                row=dict(kolej=hold,model=model_type,varianta=version,**hodnot(yte,p))
                results.append(row)
                print(f' {model_type} {version}: MCC {row["MCC"]:+.3f}; F1_0 {row["F1_0"]:.3f}; '
                      f'recall {row["Recall_0"]:.3f}; FP {row["FP"]}',flush=True)
    p=SLOZKA/'LOCO_D_ocekavana_odezva_vysledky.csv'
    q=SLOZKA/'LOCO_D_ocekavana_odezva_regrese.csv'
    pd.DataFrame(results).to_csv(p,index=False,sep=';',decimal=',',encoding='utf-8-sig')
    pd.DataFrame(res_summary).to_csv(q,index=False,sep=';',decimal=',',encoding='utf-8-sig')
    print(f'\nUlozeno: {p}\nUlozeno: {q}\nHotovo.',flush=True)

if __name__=='__main__':
    main()
