import socket
import json

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range


class ToFPublisher(Node):

    def __init__(self):
        super().__init__("tof_publisher")

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 5005))
        self.sock.setblocking(False)

        self.publishers_ = {}

        for name in ["front", "left", "right", "top"]:

            topic = f"/quadrotor/{name}_tof_driver_node/range"

            self.publishers_[name] = self.create_publisher(
                Range, topic, 10
            )

        self.timer = self.create_timer(0.02, self.receive)

    def receive(self):

        try:
            data, _ = self.sock.recvfrom(4096)
        except BlockingIOError:
            return

        measurements = json.loads(data.decode("utf-8"))

        for name, distance in measurements.items():

            msg = Range()

            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = f"quadrotor/tof/{name}"

            msg.radiation_type = Range.INFRARED
            msg.field_of_view = 0.0
            msg.min_range = 0.04
            msg.max_range = 3.6
            msg.range = float(distance)

            self.publishers_[name].publish(msg)


def main():

    rclpy.init()
    node = ToFPublisher()

    try:
        rclpy.spin(node)
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()