import torch
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from data.dataset import AeroGestDataset
from models.aerogest import AeroGest

device = torch.device("cuda")

model = AeroGest().to(device)

checkpoint = torch.load(
    "checkpoints/best_model.pt",
    map_location="cpu"
)

model.probe.load_state_dict(checkpoint["probe"])
model.heads.load_state_dict(checkpoint["heads"])

model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])

dataset = AeroGestDataset("test")

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=4
)

gesture_true = []
gesture_pred = []

speed_true = []
speed_pred = []

with torch.no_grad():

    for clips, gestures, speeds in tqdm(loader):

        outputs = model(clips.to(device))

        gesture_pred.extend(
            outputs["gesture_logits"].argmax(dim=1).cpu().tolist()
        )

        speed_pred.extend(
            outputs["speed_logits"].argmax(dim=1).cpu().tolist()
        )

        gesture_true.extend(gestures.tolist())
        speed_true.extend(speeds.tolist())

gesture_match = np.array(gesture_true) == np.array(gesture_pred)
speed_match = np.array(speed_true) == np.array(speed_pred)

print("\n--- TEST RESULTS ---")

print(f"Gesture accuracy: {gesture_match.mean():.2%}")
print(f"Speed accuracy: {speed_match.mean():.2%}")
print(f"Joint accuracy: {(gesture_match & speed_match).mean():.2%}")

print("\n--- GESTURE REPORT ---")

print(classification_report(
    gesture_true,
    gesture_pred,
    labels=list(range(6)),
    target_names=[
        "Down", "Left", "Right",
        "Rotate left", "Rotate right", "Up"
    ],
    zero_division=0
))

print("\n--- SPEED REPORT ---")

print(classification_report(
    speed_true,
    speed_pred,
    labels=[0, 1],
    target_names=["Slow", "Fast"],
    zero_division=0
))

print("\nGesture confusion matrix:")
print(confusion_matrix(gesture_true, gesture_pred, labels=list(range(6))))

print("\nSpeed confusion matrix:")
print(confusion_matrix(speed_true, speed_pred, labels=[0, 1]))
