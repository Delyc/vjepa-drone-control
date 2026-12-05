import torch

from data.dataset import AeroGestDataset
from models.encoder import VJEPAEncoder

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = AeroGestDataset("val")
model = VJEPAEncoder().to(device)
model.eval()

clip, gesture, speed = dataset[0]

# Add batch dimension
x = clip.unsqueeze(0).to(device)

with torch.no_grad():
    z = model(x)

print("Device:", device)
print("Input shape:", x.shape)
print("Output shape:", z.shape)
print("Finite embeddings:", torch.isfinite(z).all().item())