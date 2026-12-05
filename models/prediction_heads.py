import torch
import torch.nn as nn


class PredictionHeads(nn.Module):

    def __init__(self, embed_dim=1024):
        super().__init__()

        self.gesture_head = nn.Linear(embed_dim, 6)
        self.speed_head = nn.Linear(embed_dim, 2)

    def forward(self, z):
        gesture_logits = self.gesture_head(z)
        speed_logits = self.speed_head(z)

        return gesture_logits, speed_logits


if __name__ == "__main__":
    model = PredictionHeads()

    z = torch.randn(2, 1024)

    gesture, speed = model(z)

    print("Gesture shape:", gesture.shape)
    print("Speed shape:", speed.shape)