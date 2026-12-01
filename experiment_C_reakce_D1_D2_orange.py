"""Experiment C: vliv explicitni zmeny odezvy a technologie D1 -> D2.
Vlozte do Orange / Python Script, neni potreba nic pripojovat ke vstupum.
Jedina uzivatelska uprava je SLOZKA. Cte K1.tab az K4.tab PRED Isolation Forestem.
Testuje predepsane, NELADENE varianty na ponechane koleji (LOCO 3+1).
Neni to zatim model ocekavane geometricke odezvy ze surovych G1-G3.
"""
from pathlib import Path
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score, recall_score, precision_score, roc_auc_score

SLOZKA = (Path(__file__).resolve().parent / 'Experiment_D')   # <-- ZMENIT
KOLEJE = ('K1','K2','K3','K4')
SEED = 42

# Rozdily jsou diagnosticke priznaky, nikoli nove technicke limity.
PAIRS = {
  'dRz': ('Rz_D2','Rz_D1'),
  'dRs': ('Rs_D2','Rs_D1'),
  'dDriftZ': ('DriftZ_D2','DriftZ_D1'),
  'dDriftS': ('DriftS_D2','DriftS_D1'),
  'dAuditZved': ('AuditZved_D2','AuditZved_D1'),
  'dSqueezeTime': ('SqueezeTime_D2','SqueezeTime_D1'),
  'dTampingDepth': ('TampingDepth_D2','TampingDepth_D1'),
  'dSpeed': ('Speed_D2','Speed_D1'),
  'dFrontOffset': ('FrontOffset_D2','FrontOffset_D1'),
}

# Zmena absolutni rezidualni odchylky: + = zhorseni, - = zlepseni
# POZOR: Rz/Rs nejsou rezidua modelu ocekavane odezvy, ale predem definovane
# technologicko-geometricke rezidualni atributy v puvodni DP.

def nacti(path):
    if not path.exists():
        raise FileNotFoundError(f'Chybi {path}')
    with path.open('r', encoding='utf-8-sig') as f:
        names=f.readline().rstrip('\r\n').split('\t')
        types=f.readline().rstrip('\r\n').split('\t')
        roles=f.readline().rstrip('\r\n').split('\t')
    if not(len(names)==len(types)==len(roles)):
        raise ValueError(f'Neplatna hlavicka Orange: {path}')
    d=pd.read_csv(path, sep='\t', skiprows=[1,2], encoding='utf-8-sig', low_memory=False, na_values=['?', ''])
    d.columns=names
    if 'Y_OK' not in d:
        raise ValueError(f'Chybi Y_OK v {path}')
    yy=pd.to_numeric(d['Y_OK'], errors='coerce')
    if yy.isna().any() or not yy.isin([0,1]).all():
        raise ValueError(f'Neplatne Y_OK: {path}')
    y=(yy.to_numpy()==0).astype(int)  # 1 = rizikova trida
    features={}
    for name,typ,role in zip(names,types,roles):
        if (typ.strip().lower() in ('continuous','c','numeric')
            and role.strip().lower() not in ('class','target','meta','m','ignore')
            and not any(q in name for q in ('G4','Y_OK','Pos','stan','Selected','IF_'))
            and 'zdvih [mm]' not in name and 'posun [mm]' not in name):
            features[name]=pd.to_numeric(d[name], errors='coerce').to_numpy(float)
    return features,y

def imputace(a,b):
    med=np.nanmedian(a,axis=0)
    med=np.where(np.isfinite(med),med,0)
    return np.where(np.isfinite(a),a,med),np.where(np.isfinite(b),b,med)

def metrics(y,p):
    pred=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(MCC=round(matthews_corrcoef(y,pred),4),
       F1_0=round(f1_score(y,pred,zero_division=0),4),
       Recall_0=round(recall_score(y,pred,zero_division=0),4),
       Precision_0=round(precision_score(y,pred,zero_division=0),4),
       AUC=round(roc_auc_score(y,p),4),
       TP=int(tp),FN=int(fn),FP=int(fp),TN=int(tn))

def main():
    dat={k:nacti(SLOZKA/(k+'.tab')) for k in KOLEJE}
    cols=sorted(set.intersection(*(set(dat[k][0]) for k in KOLEJE)))
    for name,(b,a) in PAIRS.items():
        if a not in cols or b not in cols:
            raise ValueError(f'Nelze vytvorit {name}: chybi {a} nebo {b}')
    # Soucasna fyzikalni sada zustava v obou variantach shodna.
    X={k:np.column_stack([dat[k][0][c] for c in cols]) for k in KOLEJE}
    Y={k:dat[k][1] for k in KOLEJE}
    extras={}
    for k in KOLEJE:
        f=dat[k][0]
        parts=[f[b]-f[a] for b,a in PAIRS.values()]
        parts.extend([np.abs(f[b])-np.abs(f[a]) for b,a in
                      [('Rz_D2','Rz_D1'),('Rs_D2','Rs_D1')]])
        extras[k]=np.column_stack(parts)
        print(f'{k}: {len(Y[k])} segmentu; rizikovych={Y[k].sum()}',flush=True)
    print(f'Zaklad: {len(cols)} fyzikalnich priznaku + IF_score; rozsireni: {extras["K1"].shape[1]} odvozenych priznaku',flush=True)
    rows=[]
    for test_k in KOLEJE:
        train_k=[k for k in KOLEJE if k!=test_k]
        xt=np.vstack([X[k] for k in train_k]); xv=X[test_k]
        yt=np.concatenate([Y[k] for k in train_k]); yv=Y[test_k]
        xt,xv=imputace(xt,xv)
        iso=IsolationForest(n_estimators=150,contamination='auto',random_state=SEED,n_jobs=1)
        iso.fit(xt)
        base_t=np.column_stack([xt,iso.decision_function(xt)])
        base_v=np.column_stack([xv,iso.decision_function(xv)])
        dt=np.vstack([extras[k] for k in train_k]); dv=extras[test_k]
        dt,dv=imputace(dt,dv)
        ext_t=np.column_stack([base_t,dt]); ext_v=np.column_stack([base_v,dv])
        for alg in ('RF','GB'):
            for variant,tx,vx in (('puvodni',base_t,base_v),('D1_D2_rozsireni',ext_t,ext_v)):
                if alg=='RF':
                    model=RandomForestClassifier(n_estimators=200,max_features=min(10,tx.shape[1]),
                        min_samples_split=10,max_depth=None,random_state=SEED,n_jobs=1)
                else:
                    model=GradientBoostingClassifier(n_estimators=200,learning_rate=.05,
                        max_depth=4,min_samples_split=5,subsample=.8,random_state=SEED)
                model.fit(tx,yt)
                p=model.predict_proba(vx)[:,list(model.classes_).index(1)]
                r={'test_kolej':test_k,'model':alg,'varianta':variant,**metrics(yv,p)}
                rows.append(r)
                print(f'{test_k} {alg} {variant}: MCC={r["MCC"]:+.3f}; F1_0={r["F1_0"]:.3f}; recall_0={r["Recall_0"]:.3f}; FP={r["FP"]}',flush=True)
    out=SLOZKA/'LOCO_D1_D2_rozsireni.csv'
    pd.DataFrame(rows).to_csv(out,sep=';',index=False,encoding='utf-8-sig',decimal=',')
    print(f'\nHOTOVO: {out}',flush=True)

main()
