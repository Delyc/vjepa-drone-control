import socket
import struct
import time
import cv2
import numpy as np
import torch

from collections import deque
from data.dataset import AeroGestDataset, GESTURES, SPEEDS
from models.aerogest import AeroGest


def receive_exact(conn, size):
    data = bytearray()

    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError("Camera disconnected")
        data.extend(chunk)

    return bytes(data)


device = torch.device("cuda")

gesture_names = {v: k for k, v in GESTURES.items()}
speed_names = {v: k for k, v in SPEEDS.items()}

model = AeroGest().to(device)

checkpoint = torch.load(
    "checkpoints/best_model.pt",
    map_location="cpu"
)

model.probe.load_state_dict(checkpoint["probe"])
model.heads.load_state_dict(checkpoint["heads"])
model.eval()

transform = AeroGestDataset("test").transform

buffer = deque(maxlen=61)
frame_count = 0
prediction = "Collecting frames..."
last_inference = 0.0

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", 8765))
    server.listen(1)

    print("Model loaded. Waiting for camera...", flush=True)

    conn, addr = server.accept()

    with conn:
        while True:
            size = struct.unpack(
                "!I", receive_exact(conn, 4)
            )[0]

            if not 0 < size <= 2_000_000:
                raise ValueError("Invalid frame size")

            data = receive_exact(conn, size)

            frame = cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is None:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            buffer.append(rgb)
            frame_count += 1

            if len(buffer) == 61 and frame_count % 15 == 0:

                start = time.monotonic()

                frames = list(buffer)[::4]

                clip = transform(frames)[0]
                clip = clip.unsqueeze(0).to(device)

                with torch.inference_mode():
                    outputs = model(clip)

                    g = outputs["gesture_logits"].softmax(dim=1)
                    s = outputs["speed_logits"].softmax(dim=1)

                gesture = gesture_names[g.argmax().item()]
                speed = speed_names[s.argmax().item()]

                prediction = (
                    f"{gesture} {speed} | "
                    f"{g.max().item():.1%} / "
                    f"{s.max().item():.1%}"
                )

                last_inference = time.monotonic() - start

                print(
                    f"{prediction} | {last_inference:.2f}s",
                    flush=True
                )

            cv2.putText(
                frame, prediction,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

            cv2.imshow("AeroGest Live Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

cv2.destroyAllWindows()