import torch.nn as nn
from transformers import AutoModelForTokenClassification


class BiLSTMNER(nn.Module):
    """Rete BiLSTM a 2 layer addestrata da zero per il riconoscimento di entità (NER)."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_labels)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids, attention_mask=None, labels=None):
        emb = self.dropout(self.embedding(input_ids))
        lstm_out, _ = self.lstm(emb)
        logits = self.classifier(self.dropout(lstm_out))

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        return {"loss": loss, "logits": logits}


class TransformerNER(nn.Module):
    """Modello Transformer pre-addestrato adattato tramite fine-tuning al task NER."""

    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.backbone = AutoModelForTokenClassification.from_pretrained(
            model_name, num_labels=num_labels
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return {"loss": outputs.loss, "logits": outputs.logits}


def build_model(model_type: str, num_labels: int, meta: dict) -> nn.Module:
    """Crea l'istanza del modello scelto."""
    if model_type == "bilstm":
        return BiLSTMNER(vocab_size=meta["vocab_size"], num_labels=num_labels)
    if model_type == "transformer":
        return TransformerNER(model_name=meta["transformer_name"], num_labels=num_labels)
    raise ValueError(f"Tipo di modello non riconosciuto: {model_type}")