import socket
import struct
import cv2
import numpy as np

def receive_exact(conn, size):
    data = bytearray()

    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError("Camera disconnected")
        data.extend(chunk)

    return bytes(data)


with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", 8765))
    server.listen(1)

    print("Waiting for Mac camera...", flush=True)

    conn, addr = server.accept()

    with conn:
        print("Camera connected:", addr)

        try:
            while True:
                size = struct.unpack("!I", receive_exact(conn, 4))[0]

                if not 0 < size <= 2_000_000:
                    raise ValueError("Invalid frame size")

                data = receive_exact(conn, size)

                frame = cv2.imdecode(
                    np.frombuffer(data, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )

                if frame is None:
                    continue

                cv2.imshow("Mac Camera on OSCAR", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()
