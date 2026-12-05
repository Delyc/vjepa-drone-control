import torch
import umap
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

train = torch.load("analysis/train_embeddings.pt")
val = torch.load("analysis/val_embeddings.pt")

gesture_names = [
    "Down", "Left", "Right",
    "Rotate left", "Rotate right", "Up"
]

speed_names = ["Slow", "Fast"]

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

for row, name in enumerate(["encoder", "probe"]):

    scaler = StandardScaler()

    X_train = scaler.fit_transform(train[name].numpy())
    X_val = scaler.transform(val[name].numpy())

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42
    )

    reducer.fit(X_train)
    embedding = reducer.transform(X_val)

    for col, (task, names) in enumerate([
        ("gesture", gesture_names),
        ("speed", speed_names)
    ]):

        ax = axes[row, col]
        labels = val[task].numpy()

        for i, label in enumerate(names):

            mask = labels == i

            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                label=label,
                s=65,
                alpha=0.8
            )

        ax.set_title(f"{name.title()} — {task.title()}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.legend()

plt.tight_layout()

plt.savefig(
    "analysis/umap_embeddings.png",
    dpi=300,
    bbox_inches="tight"
)

print("Visualization saved.")