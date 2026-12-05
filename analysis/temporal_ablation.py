import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from data.dataset import AeroGestDataset
from models.encoder import VJEPAEncoder

torch.manual_seed(42)

device = torch.device("cuda")

encoder = VJEPAEncoder().to(device)
encoder.eval()

train = torch.load(
    "analysis/train_embeddings.pt",
    map_location="cpu"
)

classifiers = {}

for task in ["gesture", "speed"]:

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42
        )
    )

    clf.fit(
        train["encoder"].numpy(),
        train[task].numpy()
    )

    classifiers[task] = clf

dataset = AeroGestDataset("val")

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=4
)

results = {
    "original": [],
    "shuffled": [],
    "static": []
}

gesture_labels = []
speed_labels = []

with torch.no_grad():

    for clips, gestures, speeds in tqdm(loader):

        clips = clips.to(device)

        shuffled = torch.stack([
            clip[:, torch.randperm(clip.shape[1],
                                   device=device)]
            for clip in clips
        ])

        static = clips[:, :, 8:9].repeat(
            1, 1, clips.shape[2], 1, 1
        )

        conditions = {
            "original": clips,
            "shuffled": shuffled,
            "static": static
        }

        for name, x in conditions.items():

            z = encoder(x).mean(dim=1)
            results[name].append(z.cpu())

        gesture_labels.append(gestures)
        speed_labels.append(speeds)

labels = {
    "gesture": torch.cat(gesture_labels).numpy(),
    "speed": torch.cat(speed_labels).numpy()
}

for name, embeddings in results.items():

    X = torch.cat(embeddings).numpy()

    print(f"\n--- {name.upper()} ---")

    for task, clf in classifiers.items():

        predictions = clf.predict(X)
        acc = accuracy_score(labels[task], predictions)

        print(f"{task} accuracy: {acc:.2%}")