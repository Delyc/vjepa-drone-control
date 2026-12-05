import math
import time
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget
from mavros_msgs.srv import SetMode


class FlightController(Node):

    def __init__(self):
        super().__init__("flight_controller")

        self.altitude = 0.5
        self.min_altitude = 0.3
        self.max_altitude = 2.0

        self.horizontal_speeds = {"slow": 0.5, "fast": 1.0}
        self.vertical_speeds = {"slow": 0.2, "fast": 0.4}

        self.rotation_speeds = {
            "slow": math.radians(15),
            "fast": math.radians(30)
        }

        self.command = "hover"
        self.speed = "slow"

        self.position = None
        self.hover_position = None
        self.yaw = None
        self.target_yaw = None

        self.active = False
        self.landing = False

        self.last_command_time = 0.0
        self.last_pose_time = 0.0
        self.command_timeout = 30.0


        self.dt = 0.05
        self.lock = threading.RLock()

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

        self.create_subscription(
            String,
            "/aerogest/command",
            self.command_callback,
            10
        )

        self.mode_client = self.create_client(
            SetMode,
            "/mavros/set_mode"
        )

        self.create_timer(
            self.dt,
            self.publish_setpoint
        )

        threading.Thread(
            target=self.read_commands,
            daemon=True
        ).start()

    def pose_callback(self, msg):
        with self.lock:
            p = msg.pose.position
            q = msg.pose.orientation

            self.position = (p.x, p.y, p.z)

            self.yaw = math.atan2(
                2 * (q.w * q.z + q.x * q.y),
                1 - 2 * (q.y**2 + q.z**2)
            )

            self.last_pose_time = time.monotonic()

    def hover(self):
        if self.position is None:
            return

        self.hover_position = self.position[:2]
        self.altitude = min(
            self.max_altitude,
            max(self.min_altitude, self.position[2])
        )

        self.target_yaw = self.yaw
        self.command = "hover"

    def command_callback(self, msg):
        self.handle_command(msg.data)

    def handle_command(self, text):
        parts = text.strip().lower().split()

        if not parts:
            return

        cmd = parts[0]
        speed = parts[1] if len(parts) > 1 else "slow"

        with self.lock:

            if self.position is None:
                return

            if self.landing:
                return

            if cmd == "start":
                self.hover()
                self.altitude = 0.5
                self.active = True
                self.get_logger().info("Controller active")
                return

            if not self.active:
                return

            if cmd == "land":
                if not self.mode_client.service_is_ready():
                    self.hover()
                    return

                self.hover()
                self.landing = True

                request = SetMode.Request()
                request.custom_mode = "AUTO.LAND"

                future = self.mode_client.call_async(request)
                future.add_done_callback(self.land_response)
                return

            if cmd == "hover":
                if self.command != "hover":
                    self.hover()
                return

            valid_commands = (
                "left",
                "right",
                "up",
                "down",
                "rotate_left",
                "rotate_right"
            )

            if cmd not in valid_commands:
                self.hover()
                return

            if speed not in ("slow", "fast"):
                self.hover()
                return

            if cmd != self.command:
                self.hover()

            self.command = cmd
            self.speed = speed
            self.last_command_time = time.monotonic()

    def land_response(self, future):
        with self.lock:
            try:
                if future.result().mode_sent:
                    self.active = False
                    self.get_logger().info(
                        "Landing mode accepted"
                    )
                    return
            except Exception:
                pass

            self.landing = False
            self.hover()

    def publish_setpoint(self):
        with self.lock:

            if not self.active or self.position is None:
                return

            now = time.monotonic()

            if now - self.last_pose_time > 1.0:
                return

            if (
                self.command != "hover"
                and now - self.last_command_time
                > self.command_timeout
            ):
                self.hover()

            msg = PositionTarget()

            msg.header.stamp = (
                self.get_clock().now().to_msg()
            )

            msg.coordinate_frame = (
                PositionTarget.FRAME_LOCAL_NED
            )

            mask = (
                PositionTarget.IGNORE_VZ
                | PositionTarget.IGNORE_AFX
                | PositionTarget.IGNORE_AFY
                | PositionTarget.IGNORE_AFZ
                | PositionTarget.IGNORE_YAW_RATE
            )

            cmd = self.command

            if cmd in ("up", "down"):

                direction = 1 if cmd == "up" else -1

                self.altitude += (
                    direction
                    * self.vertical_speeds[self.speed]
                    * self.dt
                )

                self.altitude = max(
                    self.min_altitude,
                    min(self.max_altitude, self.altitude)
                )

            elif cmd in ("rotate_left", "rotate_right"):

                direction = (
                    1 if cmd == "rotate_left" else -1
                )

                self.target_yaw += (
                    direction
                    * self.rotation_speeds[self.speed]
                    * self.dt
                )

                self.target_yaw = math.atan2(
                    math.sin(self.target_yaw),
                    math.cos(self.target_yaw)
                )

            msg.position.z = self.altitude
            msg.yaw = self.target_yaw

            if cmd in ("left", "right"):

                direction = 1 if cmd == "left" else -1
                speed = self.horizontal_speeds[self.speed]

                msg.type_mask = (
                    mask
                    | PositionTarget.IGNORE_PX
                    | PositionTarget.IGNORE_PY
                )

                msg.velocity.x = (
                    -direction * speed * math.sin(self.yaw)
                )

                msg.velocity.y = (
                    direction * speed * math.cos(self.yaw)
                )

            else:

                msg.type_mask = (
                    mask
                    | PositionTarget.IGNORE_VX
                    | PositionTarget.IGNORE_VY
                )

                msg.position.x = self.hover_position[0]
                msg.position.y = self.hover_position[1]

            self.publisher.publish(msg)

    def read_commands(self):
        while rclpy.ok():
            try:
                cmd = input("Command: ")
                self.handle_command(cmd)

            except EOFError:
                return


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