# Report di analisi — `chessData.csv`

Analisi eseguita in streaming il 2 dicembre 2026 su `data/raw/chessData.csv` (795 MB, 12.958.035 righe dati). Nessuna etichetta è stata convertita e non è stato eseguito training.

## Provenienza e convenzione delle valutazioni

**Documentato:** il repository upstream [r2dev2/ChessData](https://github.com/r2dev2/ChessData) dichiara 12.958.035 valutazioni e indica il Contributor come modalità di generazione. Il suo script [`evalfen.py`](https://github.com/r2dev2/ChessData/blob/master/contribute/evalfen.py) analizza ciascuna FEN con Stockfish a depth 22 e scrive `str(info["score"].white())`. La documentazione di [python-chess](https://python-chess.readthedocs.io/en/stable/engine.html) definisce `PovScore.white()` come score dal punto di vista del Bianco. Il codice Stockfish 11 [formatta CP e mate in UCI](https://github.com/official-stockfish/Stockfish/blob/sf_11/src/uci.cpp#L1163-L1188); il relativo formato UCI conserva un segno per il lato favorevole.

**Conclusione sulla semantica:** la pipeline upstream documentata produce etichette con punto di vista Bianco: CP positivi favoriscono il Bianco, CP negativi il Nero; mate positivo indica mate a favore del Bianco e mate negativo a favore del Nero. Il CSV locale ha esattamente il numero di righe dichiarato dal repository upstream, coerente con quella provenienza. Non è stato possibile confrontare un checksum del CSV Kaggle con l’artefatto locale; la conclusione deriva quindi dal codice di generazione upstream e dalla corrispondenza del conteggio, non da una verifica crittografica dell’identità binaria.

**Verifica statistica:** le prime 100.000 righe hanno media CP +58,05 quando muove il Bianco e +16,72 quando muove il Nero. Sull’intero dataset le medie sono rispettivamente +61,23 e +29,81. Questa asimmetria non prova da sola la prospettiva del segno; è compatibile con dati white-relative e non è stata usata per sovrascrivere l’evidenza del codice upstream. Non è stata rieseguita Stockfish sulle posizioni, quindi non c’è un confronto sperimentale indipendente engine-vs-label.

## Qualità dei dati e FEN

| Misura | Risultato |
|---|---:|
| Righe dati | 12.958.035 |
| CSV malformati / etichette non valide | 0 / 0 |
| FEN strutturalmente valide | 12.958.035 (100%) |
| FEN strutturalmente non valide | 0 |
| Posizioni senza almeno un re / senza entrambi | 0 / 0 |
| Pedoni sulla prima o ottava traversa | 0 |
| Bianco / Nero al tratto | 6.473.905 / 6.484.130 |
| Casella en passant presente / assente | 20.740 / 12.937.295 |
| FEN duplicate probabili | 3.201 |

La validità FEN è **strutturale**, secondo `FenParser`; non dimostra che ogni posizione sia legalmente raggiungibile. I duplicati sono rilevati con un Bloom filter di 2^30 bit e 7 hash (128 MiB fissi): 3.201 è un conteggio probabilistico, non esatto. Il tasso teorico di falsi positivi al numero di righe osservato è circa 2,4×10⁻⁸ per query, prima di considerare i duplicati reali.

Diritti di arrocco (conteggi esatti): `-` 11.816.449; `K` 69.893; `Q` 20.618; `k` 92.230; `q` 28.253; `KQ` 258.765; `Kk` 7.857; `Kq` 941; `Qk` 960; `Qq` 1.338; `kq` 311.795; `KQk` 19.466; `KQq` 5.543; `Kkq` 17.480; `Qkq` 5.280; `KQkq` 301.167.

## Statistiche CP

Sono 12.767.881 etichette numeriche. Minimo, massimo, media, deviazione standard, conteggi estremi e intervalli sono calcolati esattamente in streaming. Deviazione standard riportata come deviazione della popolazione. Mediana e percentili sono stime da reservoir uniforme di 100.000 valori, seed 42.

| Statistica | Valore CP |
|---|---:|
| Minimo / massimo | -15.312 / +15.319 |
| Media | +45,51 |
| Deviazione standard | 813,89 |
| Mediana stimata | +13 |
| P1 / P5 | -1.738 / -578 |
| P25 / P50 / P75 | -72 / +13 / +143 |
| P95 / P99 | +715 / +2.138 |
| `abs(CP) >= 1000` | 585.891 |

Distribuzione per intervallo (conteggi esatti):

| Intervallo CP | Righe |
|---|---:|
| <= -1000 | 251.592 |
| -999 .. -500 | 497.533 |
| -499 .. -100 | 1.990.488 |
| -99 .. -1 | 1.986.185 |
| 0 | 1.261.356 |
| 1 .. 99 | 2.719.444 |
| 100 .. 499 | 3.047.839 |
| 500 .. 999 | 679.145 |
| >= 1000 | 334.299 |

Gli estremi arrivano a circa ±15.3k CP. Sono insoliti e vanno conservati come categoria da investigare, ma non sono stati dichiarati corrotti in assenza di una regola di validazione basata sulla generazione Stockfish 11.

## Etichette mate

Conteggi esatti: 190.154 mate totali; 105.658 positivi, 78.377 negativi e 6.119 zero. Distanza non-zero minima/massima: 1/64.

| Distanza | Conteggio |
|---|---:|
| 0 | 6.119 |
| 1–3 | 49.042 |
| 4–7 | 64.216 |
| 8–15 | 61.375 |
| 16–31 | 9.081 |
| 32+ | 321 |

Le etichette mate restano distinte dai CP e non sono convertite. Opzioni per la fase successiva:

1. **Head separato:** regressione CP sulle sole etichette CP e classificatore mate/non-mate con lato e distanza separati. Mantiene semantiche pulite; richiede una decisione su inferenza e calibrazione tra le teste.
2. **Target multi-task:** una testa per CP e una per outcome/distanza mate. Riusa la rappresentazione comune; la loss e lo sbilanciamento tra CP/mate richiedono pesi e validazione accurati.
3. **Classi discrete mate:** classi per segno e distanza raggruppata. Robusta agli estremi e semplice da valutare; perde granularità, soprattutto oltre le distanze frequenti.

Raccomandazione: mantenere CP come regressione separata e trattare mate come task classificatorio distinto nella prima baseline; valutare la distanza mate in fasce, senza mappare mate in CP. Nessuna strategia è stata applicata ai dati.

## Metodo e limiti

`StreamReader` processa una riga alla volta. Statistiche dei momenti e bucket CP sono esatte; quantili approssimati con reservoir; duplicati probabilistici con memoria fissa; esempi limitati a cinque per categoria. L’interruzione Ctrl+C non scrive report parziali. L’analisi completa è durata circa 30 secondi nel workspace. Il dataset resta locale e ignorato da Git.
