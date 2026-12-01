# Jednotné kontrolované porovnání V1 / I / V2

Autoritativní Python experiment diplomové práce: LOCO 3+1, 24 běhů, 4 koleje, 3 reprezentace a 2 klasifikátory. Pozitivní třídou pro metriky je riziko (Y_OK=0); rozhodovací práh 0.5. Imputace a Isolation Forest jsou naučeny pouze na trénovacích datech. Skript používá nezměněné funkce experimentu I, kontroluje shodu segmentů a štítků, zachovaných atributů a 20 odpovídajících atributů I/V2. Nejde o nezávislou externí validaci.

Z kořene repozitáře po doplnění oprávněných vstupů a instalaci requirements:

```bash
python Finalni_srovnani/srovnani_V1_I_V2.py --out reprodukce/finalni
```

`--root` může ukazovat na jinou pracovní kopii obsahující originální skript I a `Experiment_D`. Bez `--out` se přepíší archivní výstupy ve `vystupy`, proto použijte odlišnou cestu. Uchovejte původní archivní CSV experimentu I pro kontrolu návaznosti.

| Soubor | Obsah |
|---|---|
| `vystupy/metriky_3plus1.csv` | 24 modelových běhů a matice záměn |
| `vystupy/souhrn_prumerne_metriky.csv` | Prosté průměry ze čtyř testovacích kolejí |
| `vystupy/seznam_priznaku.csv` | 44 / 58 / 62 vstupů před přidáním IF_score; celkem 45 / 59 / 63 |
| `vystupy/kontrola_navaznosti_I.csv` | Porovnání archivního a společného srovnání |
| `vystupy/protokol.json` | Parametry, verze knihoven, SHA-256 vstupů |
| `grafy/*.pdf` | Grafy MCC |

`predikce_segmentu.csv` vzniká při reprodukci, není v tomto veřejném balíčku. Soubor obsahuje staničení a štítky; nesdílejte jej bez povolení. `vytvor_grafy.py` generuje grafy z archivních metrik. Finální CSV používají desetinnou tečku. Původní skript I je zachován po bajtech včetně neaktivní historické cesty, kterou hlavní skript při importu přenastaví. `.gitattributes` brání automatické změně konců řádků u tohoto souboru.
