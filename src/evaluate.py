import json
import os
import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DATA_CACHE_DIR,
    ID2LABEL,
    LABEL_LIST,
    METRICS_PATH,
    MODEL_TYPE,
)
from src.models import build_model


def evaluate():
    """Valuta il modello addestrato sul test split calcolando Precision, Recall e F1 per entità."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cache_dir = os.path.join(DATA_CACHE_DIR, MODEL_TYPE)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pt")

    with open(os.path.join(model_cache_dir, "step_done.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    test_data = torch.load(os.path.join(model_cache_dir, "test.pt"), weights_only=True)
    test_dataset = TensorDataset(
        test_data["input_ids"], test_data["attention_mask"], test_data["labels"]
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(MODEL_TYPE, num_labels=len(LABEL_LIST), meta=meta).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs["logits"], dim=-1).cpu().tolist()
            labels_list = labels.tolist()

            for pred_seq, label_seq in zip(predictions, labels_list):
                true_tags, pred_tags = [], []
                for p_id, l_id in zip(pred_seq, label_seq):
                    if l_id != -100:
                        true_tags.append(ID2LABEL[l_id])
                        pred_tags.append(ID2LABEL[p_id])
                y_true.append(true_tags)
                y_pred.append(pred_tags)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, digits=4)

    print(f"\n=== RISULTATI VALUTAZIONE TEST SPLIT ({MODEL_TYPE.upper()}) ===")
    print(report_str)

    results = {
        "model_type": MODEL_TYPE,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "detailed_report": report_str,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Metriche salvate in {METRICS_PATH}")


if __name__ == "__main__":
    evaluate()