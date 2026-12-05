import socket
import json
import time


class ToFSender:

    def __init__(self, sensors, host="127.0.0.1", port=5005):

        self.sensors = sensors
        self.address = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.interval = 0.2  # 5 Hz
        self.last_sent = time.monotonic()

    def send(self):

        now = time.monotonic()

        if now - self.last_sent < self.interval:
            return

        measurements = {}

        for name, sensor in self.sensors.items():

            if name == "bottom":
                continue

            distance = sensor.read()

            measurements[name] = (
                distance if distance is not None else 999.0
            )

        data = json.dumps(measurements).encode("utf-8")

        self.sock.sendto(data, self.address)

        self.last_sent += self.interval

    def close(self):
        self.sock.close()