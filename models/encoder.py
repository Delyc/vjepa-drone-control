import torch
import torch.nn as nn


class VJEPAEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder, _ = torch.hub.load(
            "./vjepa2",
            "vjepa2_vit_large",
            source="local",
            pretrained=True,
            num_frames=16
        )

        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.embed_dim = self.encoder.embed_dim

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(x)


if __name__ == "__main__":
    model = VJEPAEncoder()

    print("Encoder loaded successfully")
    print("Embedding dimension:", model.embed_dim)
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters()
              if p.requires_grad))