"""Vytvori obrazky MCC z csv vystupu kontrolovaneho srovnani (PDF/PNG)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
DATA=HERE/'vystupy'/'metriky_3plus1.csv'
OUT=HERE/'grafy'
OUT.mkdir(exist_ok=True)
df=pd.read_csv(DATA)
variants=['V1','I','V2']; tracks=['K1','K2','K3','K4']
for model in ['RF','GB']:
    fig, ax=plt.subplots(figsize=(8.3,4.5))
    x=np.arange(len(tracks))
    width=0.24
    for j,variant in enumerate(variants):
        row=df[(df.model==model)&(df.varianta==variant)].set_index('test_kolej').loc[tracks]
        ax.bar(x+(j-1)*width,row.MCC.to_numpy(),width,label=variant)
    ax.axhline(0,color='gray',linewidth=0.9)
    ax.set_xticks(x,tracks)
    ax.set_ylim(-0.3,0.65)
    ax.set_ylabel('MCC')
    ax.set_xlabel('Testovací kolej (ostatní tři koleje použity pro trénování)')
    ax.set_title(f'Kontrolované srovnání V1 / I / V2 — {model} (režim 3+1)')
    ax.legend(title='Reprezentace')
    ax.grid(axis='y',alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT/f'mcc_3plus1_{model}.pdf')
    fig.savefig(OUT/f'mcc_3plus1_{model}.png',dpi=180)
    plt.close(fig)
print('Grafy vytvoreny ve',OUT)
