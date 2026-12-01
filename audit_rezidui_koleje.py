"""Popisny audit rezidui D1/D2 ze souboru E_segmenty.csv (bez zmeny Y_OK).
Pouziva pouze standardni knihovnu Pythonu. Vstup musi pochazet z experimentu E.
Nelze z nej samostatne stanovit, zda nulove reziduum vzniklo pravidlem |korekce| < 3 mm.
"""
from pathlib import Path
import csv
import statistics
from collections import defaultdict

SLOZKA = Path(__file__).resolve().parent
IN = (Path(__file__).resolve().parent / 'Experiment_D') / 'E_segmenty.csv'
OUT = (Path(__file__).resolve().parent / 'Experiment_D')/ 'AUDIT_rezidua_rozlozeni.csv'
cols = ['Rz_D1','Rz_D2','Rs_D1','Rs_D2']
with IN.open('r',encoding='utf-8-sig', newline='') as fh:
    rows=list(csv.DictReader(fh, delimiter=';'))

def f(x): return float(x.replace(',','.'))
by=defaultdict(list)
for r in rows: by[r['kolej']].append(r)
results=[]
for kol, rr in sorted(by.items()):
    overall = sum(int(x['Y_OK']) == 0 for x in rr)
    for col in cols:
        pairs=[(f(x[col]), int(x['Y_OK']) == 0) for x in rr]
        v=sorted(abs(a) for a,_ in pairs)
        for category, pred in [('presna_nula',lambda a: abs(a)<1e-9),
                               ('abs_vetsi_100',lambda a: abs(a)>100),
                               ('abs_max_20',lambda a: abs(a)<=20),
                               ('abs_20_az_100',lambda a: 20<abs(a)<=100)]:
            select=[fault for a,fault in pairs if pred(a)]
            n=len(select)
            results.append({'kolej':kol,'priznak':col,'skupina':category,
             'segmentu_celkem':len(rr),'zavad_celkem':overall,
             'podil_zavad_celkem_pct':round(overall/len(rr)*100,2),
             'skupina_segmentu':n,'skupina_zavad':sum(select),
             'skupina_zavad_pct':round(sum(select)/n*100,2) if n else '',
             'skupina_podil_v_koleji_pct':round(n/len(rr)*100,2),
             'median_abs_rezidua':round(statistics.median(v),2),
             'p90_abs_rezidua':round(v[int(.9*(len(v)-1))],2),
             'p99_abs_rezidua':round(v[int(.99*(len(v)-1))],2)})
with OUT.open('w',encoding='utf-8-sig',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=results[0].keys(),delimiter=';')
    w.writeheader();w.writerows(results)
print(f'Ulozeno: {OUT}; {len(results)} skupin. Nula neznamena automaticky korekci pod 3 mm.')
