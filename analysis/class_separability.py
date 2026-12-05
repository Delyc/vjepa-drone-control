import torch
import torch.nn.functional as F


def class_similarity(z, labels):

    z = F.normalize(z, dim=1)
    similarities = z @ z.T

    same_class = labels[:, None] == labels[None, :]
    diagonal = torch.eye(len(z), dtype=torch.bool)

    intra_mask = same_class & ~diagonal
    inter_mask = ~same_class

    intra = similarities[intra_mask].mean().item()
    inter = similarities[inter_mask].mean().item()

    return intra, inter


for split in ["train", "val"]:

    data = torch.load(
        f"analysis/{split}_embeddings.pt",
        map_location="cpu"
    )

    print(f"\n--- {split.upper()} ---")

    for name in ["encoder", "probe"]:

        print(f"\n{name.upper()}")

        for task in ["gesture", "speed"]:

            intra, inter = class_similarity(
                data[name].float(),
                data[task]
            )

            print(f"\n{task.upper()}")
            print(f"Intra-class similarity: {intra:.4f}")
            print(f"Inter-class similarity: {inter:.4f}")
            print(f"Separation gap: {intra - inter:.4f}")