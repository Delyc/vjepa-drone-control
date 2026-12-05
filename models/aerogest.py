import torch
import torch.nn as nn

from models.encoder import VJEPAEncoder
from models.attentive_probe import AttentiveProbe
from models.prediction_heads import PredictionHeads


class AeroGest(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = VJEPAEncoder()
        self.probe = AttentiveProbe(embed_dim=1024)
        self.heads = PredictionHeads(embed_dim=1024)

    def forward(self, x):

        tokens = self.encoder(x)

        z = self.probe(tokens)

        gesture_logits, speed_logits = self.heads(z)

        return {
            "tokens": tokens,
            "embedding": z,
            "gesture_logits": gesture_logits,
            "speed_logits": speed_logits
        }


if __name__ == "__main__":

    model = AeroGest()
    model.eval()

    x = torch.randn(1, 3, 16, 256, 256)

    with torch.no_grad():
        outputs = model(x)

    for name, value in outputs.items():
        print(name, value.shape)

    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters()
              if p.requires_grad))