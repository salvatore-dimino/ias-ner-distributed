import os
import random
import numpy as np
import torch

# Seed casuale fisso per rendere gli esperimenti riproducibili
SEED = 42

# Modello selezionabile: "bilstm" (da zero) oppure "transformer" (fine-tuning)
MODEL_TYPE = os.getenv("MODEL_TYPE", "bilstm").lower()
TRANSFORMER_NAME = os.getenv("TRANSFORMER_NAME", "dbmdz/bert-base-italian-xxl-cased")

# Dataset WikiANN in lingua italiana
DATASET_NAME = "wikiann"
DATASET_LANG = "it"

# Cartelle e file di output condivisi tramite volume Docker
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "/app/artifacts")
DATA_CACHE_DIR = os.path.join(ARTIFACTS_DIR, "preprocessed")
CHECKPOINT_DIR = os.path.join(ARTIFACTS_DIR, "checkpoints", MODEL_TYPE)
METRICS_PATH = os.path.join(ARTIFACTS_DIR, f"metrics_{MODEL_TYPE}.json")

# Etichette BIO del dataset WikiANN
LABEL_LIST = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}

# Parametri principali di addestramento
MAX_LEN = 128
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "3"))
LR_BILSTM = 1e-3
LR_TRANSFORMER = 3e-5


def set_global_seed(seed: int = SEED) -> None:
    """Imposta i seed per Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)