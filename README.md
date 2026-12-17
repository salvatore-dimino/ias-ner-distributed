# Sistema Distribuito per Named Entity Recognition (NER) su WikiANN (it)

Elaborato per l'insegnamento di **Intelligenza Artificiale Scalabile** (Università Telematica San Raffaele Roma).

## Descrizione del Sistema
Il sistema addestra e valuta un modello per il task di **Named Entity Recognition (NER)** sullo split italiano del dataset pubblico **WikiANN** (`Hugging Face Datasets`), con supporto per due opzioni configurabili tramite `MODEL_TYPE`:
- `bilstm` (predefinita): rete BiLSTM bidirezionale a 2 layer addestrata da zero.
- `transformer`: fine-tuning del modello `dbmdz/bert-base-italian-xxl-cased`.

## Pattern Architetturali Implementati
- **Pipeline**: separa preparazione dei dati (`src/data_pipeline.py`), addestramento distribuito (`src/train_ddp.py`) e valutazione sul test set (`src/evaluate.py`).
- **Data Parallelism**: addestramento distribuito sincrono tramite PyTorch `DistributedDataParallel` (`DDP`) e `DistributedSampler` su due container coordinati (`worker-master` e `worker-node`).
- **Step Memoization & Checkpointing**: evita di ricalcolare i dati già preprocessati (`step_done.json` e file `.pt`) e salva checkpoint periodici (`latest_checkpoint.pt`) per riprendere il training in caso di interruzione.

## Requisiti
- Docker Engine e Docker Compose

## Come Eseguire il Sistema

### 1. Con BiLSTM addestrata da zero
```bash
docker compose up --build