import json
import os
import threading
import time

import numpy as np
import tf2_ros
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision import rotation

ROS1 = os.environ.get("ROS_VERSION") == "1"
FRAME = "aruco_map" if ROS1 else os.environ.get("CLOVER_MAP_FRAME", "map")


def seconds(stamp):
    return stamp.to_sec() if ROS1 else stamp.sec + stamp.nanosec * 1e-9


class Drone:
    def __init__(self):
        self.data = {}
        self.clock = 0.0
        self.clock_seen = 0.0
        self.received = []
        self.subs = []
        if ROS1:
            import rospy
            from clover.srv import GetTelemetry, Navigate
            from mavros_msgs.srv import CommandLong
            from std_srvs.srv import Trigger

            rospy.init_node("lep_mission", disable_signals=True)
            self.tf = tf2_ros.Buffer()
            self.listener = tf2_ros.TransformListener(self.tf)
            self.navigate = rospy.ServiceProxy("navigate", Navigate)
            self.telemetry = rospy.ServiceProxy("get_telemetry", GetTelemetry)
            self.landing = rospy.ServiceProxy("land", Trigger)
            self.force = rospy.ServiceProxy("/mavros/cmd/command", CommandLong)
            self.pub = rospy.Publisher("/insulators", String, queue_size=1, latch=True)

            def subscribe(topic, typ, cb):
                self.subs.append(rospy.Subscriber(topic, typ, cb, queue_size=1, buff_size=4000000))
        else:
            import rclpy
            from clover2 import Clover2
            from rclpy.parameter import Parameter
            from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data

            self.api = Clover2("lep_pilot")
            if not rclpy.ok():
                rclpy.init()
            self.node = rclpy.create_node(
                "lep_mission",
                parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
            )
            self.tf = tf2_ros.Buffer()
            self.listener = tf2_ros.TransformListener(self.tf, self.node)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub = self.node.create_publisher(String, "/insulators", latched)

            def subscribe(topic, typ, cb):
                self.subs.append(
                    self.node.create_subscription(
                        typ,
                        topic,
                        cb,
                        latched if topic == "/insulators" else qos_profile_sensor_data,
                    )
                )

        def tick(msg):
            now = seconds(msg.clock)
            if now != self.clock:
                self.clock = now
                self.clock_seen = time.monotonic()

        subscribe("/clock", Clock, tick)
        subscribe("/insulators", String, self.receive)
        for cam in ("main", "front"):
            prefix = "/" + cam + "_camera" + ("" if ROS1 else "/camera") + "/"
            for field, typ in [("image_raw", Image), ("camera_info", CameraInfo)]:

                def save(msg, key=(cam, field)):
                    if key[1] == "image_raw":
                        self.data[key] = (self.data.get(key, ()) + (msg,))[-5:]
                    else:
                        self.data[key] = msg

                subscribe(prefix + field, typ, save)
        if not ROS1:
            from rclpy.executors import SingleThreadedExecutor

            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            threading.Thread(target=self.executor.spin, daemon=True).start()

    def receive(self, msg):
        self.received = json.loads(msg.data)["insulators"]

    def publish(self, rows):
        msg = String()
        msg.data = json.dumps({"frame_id": "aruco_map", "insulators": rows}, ensure_ascii=False)
        self.pub.publish(msg)

    def transform(self, target, source, stamp):
        if not ROS1:
            from rclpy.time import Time

            stamp = Time.from_msg(stamp)
        t = self.tf.lookup_transform(target, source, stamp).transform
        return np.array([t.translation.x, t.translation.y, t.translation.z]), rotation(t.rotation)

    def camera(self, name, target):
        info = self.data[(name, "camera_info")]
        K = np.array(info.K if ROS1 else info.k).reshape(3, 3)
        if min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("Нет калибровки " + name)
        for img in reversed(self.data[(name, "image_raw")]):
            age = self.clock - seconds(img.header.stamp)
            if not -0.1 <= age < 1.0 or img.header.frame_id != info.header.frame_id:
                continue
            if (info.width, info.height) != (img.width, img.height):
                raise ValueError("Размеры кадра и калибровки различаются")
            try:
                tf = self.transform(target, img.header.frame_id, img.header.stamp)
                return img, K, tf
            except tf2_ros.TransformException:
                continue
        raise ValueError("Ожидание кадра и TF " + name)

    def position(self):
        p = self.telemetry(frame_id=FRAME) if ROS1 else self.api.get_position(FRAME)
        values = np.array([p.x, p.y, p.z, p.yaw])
        if not np.all(np.isfinite(values)):
            raise ValueError("Нет положения в системе карты")
        return values

    def go(self, x, y, z, yaw, up=False):
        frame = ("body" if ROS1 else "base_link") if up else FRAME
        if ROS1:
            result = self.navigate(x=x, y=y, z=z, yaw=yaw, speed=0.65, frame_id=frame, auto_arm=up)
            if not result.success:
                raise RuntimeError(result.message)
        else:
            self.goal = self.api.navigate(frame_id=frame, x=x, y=y, z=z, yaw=yaw, speed=0.65)

    def armed(self):
        return self.telemetry(frame_id="body").armed if ROS1 else self.api.is_armed()

    def land(self):
        if ROS1:
            result = self.landing()
            if not result.success:
                raise RuntimeError(result.message)
        else:
            self.cancel_goal()
            if not self.api.land():
                raise RuntimeError("Clover не подтвердил посадку")

    def cancel_goal(self):
        goal = getattr(self, "goal", None)
        if goal:
            try:
                goal.cancel()
            except Exception:
                pass
            self.goal = None

    def kill(self):
        if ROS1:
            result = self.force(
                broadcast=False,
                command=400,
                confirmation=0,
                param1=0,
                param2=21196,
                param3=0,
                param4=0,
                param5=0,
                param6=0,
                param7=0,
            )
            if not result.success:
                raise RuntimeError("Симулятор отклонил дизарм")
        else:
            self.cancel_goal()
            if not self.api.disarm():
                raise RuntimeError("Clover не подтвердил дизарм")
