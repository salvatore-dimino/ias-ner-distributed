import json
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from src.config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    EPOCHS,
    LABEL_LIST,
    LR_BILSTM,
    LR_TRANSFORMER,
    MODEL_TYPE,
    set_global_seed,
)
from src.data_pipeline import run_data_pipeline
from src.models import build_model


def setup_distributed():
    """Avvia la comunicazione tra i processi/nodi distribuiti."""
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed():
    """Chiude il gruppo di processi distribuiti."""
    dist.destroy_process_group()


def load_split_dataset(cache_dir: str, split: str) -> TensorDataset:
    """Carica i tensori salvati per uno split (es. train)."""
    data = torch.load(os.path.join(cache_dir, f"{split}.pt"), weights_only=True)
    return TensorDataset(data["input_ids"], data["attention_mask"], data["labels"])


def train():
    set_global_seed()
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Fase 1: dati pronti (Step Memoization) e sincronizzazione di tutti i worker
    cache_dir = run_data_pipeline(rank=rank)
    dist.barrier()

    with open(os.path.join(cache_dir, "step_done.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_dataset = load_split_dataset(cache_dir, "train")
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)

    model = build_model(MODEL_TYPE, num_labels=len(LABEL_LIST), meta=meta).to(device)
    ddp_model = DDP(
        model,
        device_ids=[local_rank] if torch.cuda.is_available() else None,
    )

    lr = LR_BILSTM if MODEL_TYPE == "bilstm" else LR_TRANSFORMER
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=lr)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pt")
    start_epoch = 0

    # Riprende dall'ultimo checkpoint salvato se presente
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        ddp_model.module.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        if rank == 0:
            print(f"[Checkpointing] Ripresa dall'epoca {start_epoch}.")

    for epoch in range(start_epoch, EPOCHS):
        train_sampler.set_epoch(epoch)
        ddp_model.train()
        total_loss = 0.0

        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = ddp_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Media dell'errore (loss) su tutti i worker partecipanti
        loss_tensor = torch.tensor([total_loss / len(train_loader)], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_global_loss = loss_tensor.item() / world_size

        if rank == 0:
            print(
                f"[DDP ({world_size} worker) | {MODEL_TYPE}] "
                f"Epoca {epoch + 1}/{EPOCHS} - Loss globale: {avg_global_loss:.4f}"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": ddp_model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_global_loss,
                },
                ckpt_path,
            )

    dist.barrier()
    cleanup_distributed()


if __name__ == "__main__":
    train()