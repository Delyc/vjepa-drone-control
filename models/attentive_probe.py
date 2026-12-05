import torch
import torch.nn as nn

from src.models.attentive_pooler import AttentivePooler


class AttentiveProbe(nn.Module):

    def __init__(self, embed_dim=1024):
        super().__init__()

        self.pooler = AttentivePooler(
            num_queries=1,
            embed_dim=embed_dim,
            num_heads=16,
            mlp_ratio=4.0,
            depth=1,
            qkv_bias=True,
            complete_block=True
        )

    def forward(self, x):
        x = self.pooler(x)
        return x.squeeze(1)


if __name__ == "__main__":
    probe = AttentiveProbe()

    x = torch.randn(2, 2048, 1024)
    z = probe(x)

    print("Input shape:", x.shape)
    print("Output shape:", z.shape)
    print("Trainable parameters:",
          sum(p.numel() for p in probe.parameters()
              if p.requires_grad))