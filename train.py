import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import AeroGestDataset
from models.aerogest import AeroGest


torch.manual_seed(42)

device = torch.device("cuda")

EPOCHS = 30
BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 0.01

Path("checkpoints").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

# Datasets
train_dataset = AeroGestDataset("train")
val_dataset = AeroGestDataset("val")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

# Model
model = AeroGest().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


def effective_rank(z):
    z = z.double()
    z = z - z.mean(dim=0)

    s = torch.linalg.svdvals(z)

    if s.sum() == 0:
        return 0.0

    p = s / s.sum()
    p = p[p > 0]

    return torch.exp(-(p * p.log()).sum()).item()


def run_epoch(loader, training):

    model.train(training)

    total_loss = 0
    gesture_loss_sum = 0
    speed_loss_sum = 0

    gesture_correct = 0
    speed_correct = 0
    joint_correct = 0
    total = 0

    embeddings = []

    with torch.set_grad_enabled(training):

        for clips, gestures, speeds in tqdm(loader):

            clips = clips.to(device)
            gestures = gestures.to(device)
            speeds = speeds.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(clips)

            gesture_logits = outputs["gesture_logits"]
            speed_logits = outputs["speed_logits"]

            gesture_loss = criterion(
                gesture_logits, gestures
            )

            speed_loss = criterion(
                speed_logits, speeds
            )

            loss = gesture_loss + speed_loss

            if training:
                loss.backward()
                optimizer.step()

            batch_size = clips.size(0)

            total_loss += loss.item() * batch_size
            gesture_loss_sum += gesture_loss.item() * batch_size
            speed_loss_sum += speed_loss.item() * batch_size

            gesture_match = (
                gesture_logits.argmax(dim=1) == gestures
            )

            speed_match = (
                speed_logits.argmax(dim=1) == speeds
            )

            gesture_correct += gesture_match.sum().item()
            speed_correct += speed_match.sum().item()

            joint_correct += (
                gesture_match & speed_match
            ).sum().item()

            total += batch_size

            if not training:
                embeddings.append(
                    outputs["embedding"].detach().cpu()
                )

    metrics = {
        "loss": total_loss / total,
        "gesture_loss": gesture_loss_sum / total,
        "speed_loss": speed_loss_sum / total,
        "gesture_acc": gesture_correct / total,
        "speed_acc": speed_correct / total,
        "joint_acc": joint_correct / total
    }

    if not training:
        z = torch.cat(embeddings)
        metrics["effective_rank"] = effective_rank(z)

    return metrics


best_val_loss = float("inf")
history = []

for epoch in range(1, EPOCHS + 1):

    print(f"\nEpoch {epoch}/{EPOCHS}")

    train_metrics = run_epoch(train_loader, training=True)
    val_metrics = run_epoch(val_loader, training=False)

    print("Train:", train_metrics)
    print("Validation:", val_metrics)

    row = {"epoch": epoch}

    for key, value in train_metrics.items():
        row[f"train_{key}"] = value

    for key, value in val_metrics.items():
        row[f"val_{key}"] = value

    history.append(row)

    pd.DataFrame(history).to_csv(
        "logs/training_history.csv",
        index=False
    )

    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]

        torch.save({
            "epoch": epoch,
            "probe": model.probe.state_dict(),
            "heads": model.heads.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_metrics": val_metrics
        }, "checkpoints/best_model.pt")

        print("Best checkpoint saved.")

