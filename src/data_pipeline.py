import json
import os
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer
from src.config import (
    DATASET_LANG,
    DATASET_NAME,
    DATA_CACHE_DIR,
    MAX_LEN,
    MODEL_TYPE,
    TRANSFORMER_NAME,
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def _download_from_repo_parquet(repo_id: str, lang: str):
    """Scarica i file parquet relativi alla lingua richiesta da un repo su Hugging Face Hub."""
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    lang_files = [
        f for f in repo_files
        if f.endswith(".parquet") and (f"/{lang}/" in f or f"{lang}-" in f or f.startswith(f"{lang}/"))
    ]
    if not lang_files:
        raise FileNotFoundError(f"Nessun file parquet per '{lang}' in '{repo_id}'.")

    data_files = {}
    for split in ["train", "validation", "test"]:
        matched = [f for f in lang_files if split in os.path.basename(f).lower()]
        if matched:
            local_paths = [
                hf_hub_download(repo_id=repo_id, filename=path, repo_type="dataset")
                for path in matched
            ]
            data_files[split] = local_paths

    if "train" not in data_files or "test" not in data_files:
        raise FileNotFoundError(f"Split train/test non trovati in '{repo_id}' per '{lang}'.")

    return load_dataset("parquet", data_files=data_files)


def load_wikiann_split(lang: str):
    """Carica WikiANN provando prima load_dataset standard e poi download diretto dei Parquet."""
    try:
        return load_dataset(DATASET_NAME, lang)
    except Exception as exc_main:
        print(f"[Data Pipeline] load_dataset('{DATASET_NAME}', '{lang}') fallito ({exc_main}). Provo download Parquet...")

    candidate_repos = [
        DATASET_NAME,
        f"unimib/{DATASET_NAME}",
        f"Babelscape/{DATASET_NAME}",
    ]
    last_err = None
    for repo_id in candidate_repos:
        try:
            return _download_from_repo_parquet(repo_id, lang)
        except Exception as exc_repo:
            last_err = exc_repo
            continue

    raise RuntimeError(f"Impossibile caricare WikiANN ('{lang}') da nessuna sorgente. Ultimo errore: {last_err}")


def build_vocab(tokenized_texts, min_freq: int = 2) -> dict:
    """Crea il vocabolario delle parole per il modello BiLSTM addestrato da zero."""
    freq = {}
    for tokens in tokenized_texts:
        for tok in tokens:
            parola = tok.lower()
            freq[parola] = freq.get(parola, 0) + 1

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for parola, conteggio in sorted(freq.items()):
        if conteggio >= min_freq:
            vocab[parola] = len(vocab)
    return vocab


def encode_bilstm_split(split_data, vocab: dict, max_len: int) -> dict:
    """Converte parole ed etichette in tensori numerici di lunghezza fissa per BiLSTM."""
    all_ids, all_labels, all_masks = [], [], []
    unk_id = vocab[UNK_TOKEN]

    for tokens, tags in zip(split_data["tokens"], split_data["ner_tags"]):
        tokens = tokens[:max_len]
        tags = tags[:max_len]

        ids = [vocab.get(t.lower(), unk_id) for t in tokens]
        mask = [1] * len(ids)

        pad_len = max_len - len(ids)
        ids.extend([0] * pad_len)
        tags = list(tags) + [-100] * pad_len
        mask.extend([0] * pad_len)

        all_ids.append(ids)
        all_labels.append(tags)
        all_masks.append(mask)

    return {
        "input_ids": torch.tensor(all_ids, dtype=torch.long),
        "attention_mask": torch.tensor(all_masks, dtype=torch.long),
        "labels": torch.tensor(all_labels, dtype=torch.long),
    }


def encode_transformer_split(split_data, tokenizer, max_len: int) -> dict:
    """Tokenizza le frasi e allinea le etichette alle parole per il Transformer."""
    tokenized = tokenizer(
        split_data["tokens"],
        truncation=True,
        padding="max_length",
        max_length=max_len,
        is_split_into_words=True,
        return_tensors="pt",
    )

    aligned_labels = []
    for i, word_labels in enumerate(split_data["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(word_labels[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        aligned_labels.append(label_ids)

    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": torch.tensor(aligned_labels, dtype=torch.long),
    }


def run_data_pipeline(rank: int = 0) -> str:
    """
    Esegue lo stadio di preparazione dati con Step Memoization.
    Solo il processo rank 0 scrive i file su disco; se esistono già, li riutilizza.
    """
    model_cache_dir = os.path.join(DATA_CACHE_DIR, MODEL_TYPE)
    sentinel_file = os.path.join(model_cache_dir, "step_done.json")

    if os.path.exists(sentinel_file):
        if rank == 0:
            print(f"[Step Memoization] Dati già pronti in {model_cache_dir}. Salto il preprocessing.")
        return model_cache_dir

    if rank == 0:
        os.makedirs(model_cache_dir, exist_ok=True)
        print(f"[Pipeline - Fase 1] Scaricamento dataset {DATASET_NAME} ({DATASET_LANG})...")
        dataset = load_wikiann_split(DATASET_LANG)

        if MODEL_TYPE == "bilstm":
            vocab = build_vocab(dataset["train"]["tokens"])
            with open(os.path.join(model_cache_dir, "vocab.json"), "w", encoding="utf-8") as f:
                json.dump(vocab, f, ensure_ascii=False)

            for split in ["train", "validation", "test"]:
                tensors = encode_bilstm_split(dataset[split], vocab, MAX_LEN)
                torch.save(tensors, os.path.join(model_cache_dir, f"{split}.pt"))

            meta = {"model_type": "bilstm", "vocab_size": len(vocab)}
        elif MODEL_TYPE == "transformer":
            tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_NAME)
            for split in ["train", "validation", "test"]:
                tensors = encode_transformer_split(dataset[split], tokenizer, MAX_LEN)
                torch.save(tensors, os.path.join(model_cache_dir, f"{split}.pt"))

            meta = {"model_type": "transformer", "transformer_name": TRANSFORMER_NAME}
        else:
            raise ValueError(f"MODEL_TYPE non supportato: {MODEL_TYPE}")

        with open(sentinel_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(f"[Pipeline - Fase 1] Dati salvati in {model_cache_dir}.")

    return model_cache_dir