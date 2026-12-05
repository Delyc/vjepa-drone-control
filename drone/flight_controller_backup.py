import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget
from mavros_msgs.srv import SetMode


class FlightController(Node):

    def __init__(self):
        super().__init__("flight_controller")

        self.altitude = 0.5
        self.speed = 0.2

        self.command = "hover"
        self.position = None
        self.hover_position = None
        self.yaw = None
        self.active = False

        self.publisher = self.create_publisher(
            PositionTarget,
            "/mavros/setpoint_raw/local",
            10
        )

        self.create_subscription(
            PoseStamped,
            "/mavros/local_position/pose",
            self.pose_callback,
            qos_profile_sensor_data
        )

        self.mode_client = self.create_client(
            SetMode, "/mavros/set_mode"
        )

        self.create_timer(0.05, self.publish_setpoint)

        threading.Thread(
            target=self.read_commands,
            daemon=True
        ).start()

    def pose_callback(self, msg):
        p = msg.pose.position
        self.position = (p.x, p.y, p.z)

        if self.yaw is None:
            q = msg.pose.orientation

            self.yaw = math.atan2(
                2 * (q.w * q.z + q.x * q.y),
                1 - 2 * (q.y**2 + q.z**2)
            )

    def publish_setpoint(self):
        if not self.active or self.position is None:
            return

        msg = PositionTarget()
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED

        msg.position.z = self.altitude
        msg.yaw = self.yaw

        mask = (
            PositionTarget.IGNORE_VZ
            | PositionTarget.IGNORE_AFX
            | PositionTarget.IGNORE_AFY
            | PositionTarget.IGNORE_AFZ
            | PositionTarget.IGNORE_YAW_RATE
        )

        if self.command == "hover":
            msg.type_mask = (
                mask
                | PositionTarget.IGNORE_VX
                | PositionTarget.IGNORE_VY
            )

            msg.position.x = self.hover_position[0]
            msg.position.y = self.hover_position[1]

        else:
            msg.type_mask = (
                mask
                | PositionTarget.IGNORE_PX
                | PositionTarget.IGNORE_PY
            )

            direction = 1 if self.command == "left" else -1

            msg.velocity.x = (
                -direction * self.speed * math.sin(self.yaw)
            )

            msg.velocity.y = (
                direction * self.speed * math.cos(self.yaw)
            )

        self.publisher.publish(msg)

    def read_commands(self):
        while rclpy.ok():
            try:
                cmd = input(
                    "Command [start/left/right/hover/land]: "
                ).strip().lower()
            except EOFError:
                cmd = "hover"

            if self.position is None:
                print("Waiting for drone position...")
                continue

            if cmd == "start":
                self.hover_position = self.position[:2]
                self.command = "hover"
                self.active = True

            elif not self.active:
                print("Type start first.")

            elif cmd in ("left", "right"):
                self.command = cmd

            elif cmd == "hover":
                self.hover_position = self.position[:2]
                self.command = "hover"

            elif cmd == "land":
                request = SetMode.Request()
                request.custom_mode = "AUTO.LAND"
                self.mode_client.call_async(request)
                print("Landing requested.")
                return

            else:
                print("Unknown command.")


def main():
    rclpy.init()
    node = FlightController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
