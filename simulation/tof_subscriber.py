import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range

from tof_math import topics_for


class ToFSubscriber(Node):

    def __init__(self):
        super().__init__("tof_subscriber")

        self.names = ["front", "left", "right", "top"]

        self.measurements = {
            name: None for name in self.names
        }

        self.subscribers = []

        for name, topic in zip(self.names, topics_for(self.names)):

            sub = self.create_subscription(
                Range,
                "/quadrotor" + topic,
                lambda msg, name=name: self.callback(msg, name),
                10
            )

            self.subscribers.append(sub)

        self.timer = self.create_timer(1.0, self.display)

    def callback(self, msg, name):
        self.measurements[name] = msg.range

    def display(self):
        print(self.measurements)


def main():
    rclpy.init()
    node = ToFSubscriber()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()