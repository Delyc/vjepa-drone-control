import torch
import torch.nn.functional as F


def effective_rank(z):
    z = z.double()
    z = z - z.mean(dim=0)

    s = torch.linalg.svdvals(z)

    if s.sum() == 0:
        return 0.0

    p = s / s.sum()
    p = p[p > 0]

    return torch.exp(-(p * p.log()).sum()).item()


def feature_variance(z):
    return z.var(dim=0).mean().item()


def cosine_similarity(z):
    z = F.normalize(z, dim=1)
    similarities = z @ z.T

    mask = ~torch.eye(len(z), dtype=torch.bool)

    return similarities[mask].mean().item()


for split in ["train", "val"]:

    data = torch.load(
        f"analysis/{split}_embeddings.pt",
        map_location="cpu"
    )

    print(f"\n--- {split.upper()} ---")

    for name in ["encoder", "probe"]:

        z = data[name].float()
        rank = effective_rank(z)
        max_rank = min(z.shape[0] - 1, z.shape[1])

        print(f"\n{name.upper()}")
        print(f"Effective rank: {rank:.4f}")
        print(f"Maximum possible rank: {max_rank}")
        print(f"Normalized rank: {rank / max_rank:.4f}")
        print(f"Feature variance: {feature_variance(z):.6f}")
        print(f"Cosine similarity: {cosine_similarity(z):.4f}")