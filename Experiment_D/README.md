# Experiment_D – historické výsledky a lokální vstupy

Složka obsahuje pouze vybrané agregované výsledky a popisy příznaků experimentů D–I, diagnostiky reziduí a kontrolu exportu V2. Název je historický, ponechaný kvůli kompatibilitě se skripty a protokolem. Výstup experimentu C nebyl v dodaných archivech.

Pro oprávněnou reprodukci vložte lokálně do této složky:

```text
Experiment_D/
  K1.tab ... K4.tab                   # původní Orange exporty před IF
  Merched_Analyza_K1.xlsx ... Merched_Analyza_K4.xlsx
  V2_export/
    K1_v2.tab ... K4_v2.tab           # nebo vytvořit skriptem V2
```

Soubor `LOCO_I_nahrada_rezidui_vysledky.csv` je archivovaná kontrola návaznosti; zachovejte ho. Pro audit `audit_rezidui_koleje.py` je nutný lokální `E_segmenty.csv`, který vytvoří experiment E. Výstupy historických skriptů mohou přepsat archivované agregace, proto je spouštějte v pracovní kopii. Skript C lze spustit přímo jako Python soubor; v Orange uzlu je nutné nastavit cestu ručně (bez předpokladu `__file__`). Pro samostatný experiment I použijte `python spust_experiment_I.py`.

Nevkládejte vstupní soubory, segmentové audity ani exporty TAB do veřejného Gitu bez oprávnění. V souboru `V2_kontrola_exportu.csv` byla změněna pouze osobní absolutní cesta na relativní; ostatní hodnoty jsou původní. Sloupec `chybejici_relat_pct` je počet chybějících hodnot relativních příznaků, nikoli procento segmentů (název z původního skriptu).
