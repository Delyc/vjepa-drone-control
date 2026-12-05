import subprocess
import os
import argparse
import torch

from data.dataset import AeroGestDataset, GESTURES, SPEEDS
from models.aerogest import AeroGest

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
args = parser.parse_args()

device = torch.device("cuda")

gesture_names = {v: k for k, v in GESTURES.items()}
speed_names = {v: k for k, v in SPEEDS.items()}

# Load trained model
model = AeroGest().to(device)

checkpoint = torch.load(
    "checkpoints/best_model.pt",
    map_location="cpu"
)

model.probe.load_state_dict(checkpoint["probe"])
model.heads.load_state_dict(checkpoint["heads"])
model.eval()

# Select clips belonging to the requested video
dataset = AeroGestDataset("test")

indices = dataset.df.index[
    dataset.df["file"] == args.video
].tolist()

if not indices:
    raise ValueError("Video not found in test split")

gesture_probs = []
speed_probs = []

with torch.inference_mode():
    for idx in indices:
        clip, _, _ = dataset[idx]

        outputs = model(
            clip.unsqueeze(0).to(device)
        )

        gesture_probs.append(
            outputs["gesture_logits"].softmax(dim=1)
        )

        speed_probs.append(
            outputs["speed_logits"].softmax(dim=1)
        )

# Average predictions across clips
g = torch.cat(gesture_probs).mean(dim=0)
s = torch.cat(speed_probs).mean(dim=0)

gesture = gesture_names[g.argmax().item()]
speed = speed_names[s.argmax().item()]

print(f"Gesture: {gesture}")
print(f"Gesture confidence: {g.max().item():.2%}")

print(f"Speed: {speed}")
print(f"Speed confidence: {s.max().item():.2%}")

print(f"Command: {gesture} {speed}")
# Require explicit confirmation before movement
command = f"{gesture} {speed}"

if input(f"Execute '{command}'? [y/N]: ").lower() == "y":
    subprocess.run([
        "env", "-u", "LD_PRELOAD",
        "apptainer", "exec",
        os.path.expanduser("~/scratch/ros2-mavros"),
        "bash", "-c",
        'source /opt/ros/jazzy/setup.bash && '
        'ros2 topic pub --once /aerogest/command '
        f'std_msgs/msg/String \'{{data: "{command}"}}\''
    ], check=True)
