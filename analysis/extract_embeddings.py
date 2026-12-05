import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import AeroGestDataset
from models.aerogest import AeroGest
from evals.video_classification_frozen.utils import make_transforms

torch.manual_seed(42)

device = torch.device("cuda")
model = AeroGest().to(device)
model.eval()

for split in ["train", "val"]:

    dataset = AeroGestDataset(split)
    dataset.training = False
    dataset.transform = make_transforms(
        training=False,
        crop_size=256
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=4
    )

    results = {
        "encoder": [],
        "probe": [],
        "gesture": [],
        "speed": []
    }

    with torch.no_grad():
        for clips, gestures, speeds in tqdm(loader, desc=split):

            clips = clips.to(device)
            outputs = model(clips)

            results["encoder"].append(
                outputs["tokens"].mean(dim=1).cpu()
            )

            results["probe"].append(
                outputs["embedding"].cpu()
            )

            results["gesture"].append(gestures)
            results["speed"].append(speeds)

    results = {
        key: torch.cat(value, dim=0)
        for key, value in results.items()
    }

    torch.save(results, f"analysis/{split}_embeddings.pt")

    for key, value in results.items():
        print(split, key, value.shape)
