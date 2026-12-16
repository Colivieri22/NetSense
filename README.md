# NetSense

Rete neurale in PyTorch che riconosce traffico di rete anomalo
(DoS, scansioni, accessi non autorizzati) a partire dalle caratteristiche
di ogni connessione.

## Fase 1: NSL-KDD

MLP con 2 strati nascosti (64 e 32 neuroni), addestrato su CPU in circa un minuto.

| Classe | Precision | Recall |
| --- | --- | --- |
| normal | 0.69 | 0.97 |
| DoS | 0.96 | 0.78 |
| Probe | 0.84 | 0.76 |
| R2L | 0.99 | 0.19 |
| U2R | 0.76 | 0.60 |

Accuracy su KDDTest+: 78.2% (99.8% sulla validation).

![Matrice di confusione](reports/confusion_matrix.png)

##Cosa ho imparato:
- **La validation inganna.** Sulla validation la rete arriva al 99.8%,
  ma è un pezzo dello stesso file del training, quindi contiene gli stessi
  attacchi. Il test di NSL-KDD invece include 17 tipi di attacco che nel
  training non ci sono: il numero che conta davvero è il 78.2% del test.
 - **Funziona bene sugli attacchi "rumorosi" ai livelli 3-4.** SYN flood
  (molte connessioni con flag S0) e port scan (molte connessioni rifiutate
  con RST) hanno firme chiare e sono quasi sempre riconosciuti.
- **Fatica sugli attacchi che si travestono da traffico normale.** Un
  tentativo di brute force, preso da solo, è una normale sessione TCP: per
  riconoscerlo bisogna contare i tentativi nel tempo, ma la rete guarda una
  connessione alla volta. Per questo la recall di R2L è solo 0.19.
- **Il rischio principale sono i falsi negativi.** Circa un terzo delle
  connessioni che la rete classifica come "normal" sono in realtà attacchi.
  Per un IDS è l'errore più grave: l'allarme non suona.
- **Le classi rare vanno pesate.** Nel training c'erano solo 52 attacchi
  U2R su 126.000: senza correzioni la rete avrebbe imparato a ignorarli.
  Dando più peso agli errori sulle classi rare, la recall di U2R è arrivata
  a 0.60 (6 attacchi su 10 trovati).
    
## Dentro la rete, in 3D

[Apri la visualizzazione interattiva](https://TUO-UTENTE.github.io/netsense/)

40 connessioni di KDDTest+ attraversano la rete una alla volta. Ogni pallina
è un neurone: più è grande e chiara, più è attivo. Le linee sono i
collegamenti con il peso più forte. Le attivazioni sono lette con i forward
hook di PyTorch, la scena è costruita con Plotly (`src/visualize3d.py`).


## Come eseguirlo

    py -V:3.14 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts/download_data.py
    python src/train.py
    python src/evaluate.py

## Prossimi passi

- Visualizzazione 3D delle attivazioni in tempo reale
- Traffico generato in laboratorio con CML