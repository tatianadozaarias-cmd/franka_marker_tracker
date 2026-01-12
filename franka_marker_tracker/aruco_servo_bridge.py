#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TwistStamped
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException


def quat_conj(q):
    # q = [x,y,z,w]
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_mul(q1, q2):
    # Hamilton product, q = [x,y,z,w]
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=float)


def quat_to_axis_angle(q):
    # q assumed normalized
    x, y, z, w = q
    w = max(-1.0, min(1.0, w))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w*w))
    if s < 1e-8:
        # angle ~ 0, axis arbitrary
        return np.array([1.0, 0.0, 0.0], dtype=float), 0.0
    axis = np.array([x/s, y/s, z/s], dtype=float)
    return axis, angle


def clamp_norm(v, max_norm):
    n = np.linalg.norm(v)
    if n < 1e-9:
        return v
    if n > max_norm:
        return v * (max_norm / n)
    return v


class ArucoServoBridge(Node):
    """
    Subscribes:  /aruco_pose (PoseStamped)  [usually in camera_frame]
    Looks up TF: planning_frame -> camera_frame, planning_frame -> ee_frame
    Publishes:   TwistStamped to MoveIt Servo (delta twist command)
    """

    def __init__(self):
        super().__init__("aruco_servo_bridge")

        # ---- Parameters (change without touching code) ----
        self.aruco_pose_topic = self.declare_parameter("aruco_pose_topic", "/aruco_pose").value

        # This MUST match your Servo config topic:
        self.cmd_twist_topic = self.declare_parameter("cmd_twist_topic", "/servo_node/delta_twist_cmds").value

        self.planning_frame = self.declare_parameter("planning_frame", "panda_link0").value
        self.ee_frame = self.declare_parameter("ee_frame", "panda_hand").value
        self.camera_frame = self.declare_parameter("camera_frame", "camera_frame").value

        # offset: keep EE in front of marker along marker Z (meters)
        self.offset_along_marker_z = float(self.declare_parameter("offset_along_marker_z", 0.20).value)

        # gains
        self.k_lin = float(self.declare_parameter("k_lin", 1.2).value)      # (m/s) per meter error
        self.k_ang = float(self.declare_parameter("k_ang", 1.5).value)      # (rad/s) per rad error

        # limits
        self.max_lin = float(self.declare_parameter("max_lin", 0.20).value)   # m/s
        self.max_ang = float(self.declare_parameter("max_ang", 0.80).value)   # rad/s

        # update rate (Hz)
        self.rate_hz = float(self.declare_parameter("rate_hz", 30.0).value)

        # ---- TF buffer/listener ----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- State ----
        self.latest_marker_pose = None  # PoseStamped

        # ---- ROS interfaces ----
        self.sub = self.create_subscription(PoseStamped, self.aruco_pose_topic, self.marker_cb, 10)
        self.pub = self.create_publisher(TwistStamped, self.cmd_twist_topic, 10)

        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_step)

        self.get_logger().info(
            "ArucoServoBridge running.\n"
            f"  aruco_pose_topic: {self.aruco_pose_topic}\n"
            f"  cmd_twist_topic : {self.cmd_twist_topic}\n"
            f"  planning_frame  : {self.planning_frame}\n"
            f"  ee_frame        : {self.ee_frame}\n"
            f"  camera_frame    : {self.camera_frame}\n"
        )

    def marker_cb(self, msg: PoseStamped):
        self.latest_marker_pose = msg

    def control_step(self):
        if self.latest_marker_pose is None:
            return

        # 1) TF: planning_frame -> camera_frame
        try:
            T_pc = self.tf_buffer.lookup_transform(
                self.planning_frame,
                self.camera_frame,
                rclpy.time.Time()
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            # No transform yet
            return

        # 2) TF: planning_frame -> ee_frame
        try:
            T_pe = self.tf_buffer.lookup_transform(
                self.planning_frame,
                self.ee_frame,
                rclpy.time.Time()
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            return

        # Current EE position in planning_frame
        p_e = np.array([
            T_pe.transform.translation.x,
            T_pe.transform.translation.y,
            T_pe.transform.translation.z
        ], dtype=float)

        q_e = np.array([
            T_pe.transform.rotation.x,
            T_pe.transform.rotation.y,
            T_pe.transform.rotation.z,
            T_pe.transform.rotation.w
        ], dtype=float)

        # Marker pose in camera_frame (from /aruco_pose)
        p_mc = np.array([
            self.latest_marker_pose.pose.position.x,
            self.latest_marker_pose.pose.position.y,
            self.latest_marker_pose.pose.position.z
        ], dtype=float)

        q_mc = np.array([
            self.latest_marker_pose.pose.orientation.x,
            self.latest_marker_pose.pose.orientation.y,
            self.latest_marker_pose.pose.orientation.z,
            self.latest_marker_pose.pose.orientation.w
        ], dtype=float)

        # Transform marker position from camera_frame to planning_frame:
        # p_mp = p_pc + R_pc * p_mc
        q_pc = np.array([
            T_pc.transform.rotation.x,
            T_pc.transform.rotation.y,
            T_pc.transform.rotation.z,
            T_pc.transform.rotation.w
        ], dtype=float)

        # rotation matrix from q_pc (manual)
        x, y, z, w = q_pc
        R_pc = np.array([
            [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
            [2*(x*y + z*w), 1-2*(x*x+z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w),   1-2*(x*x+y*y)]
        ], dtype=float)

        p_pc = np.array([
            T_pc.transform.translation.x,
            T_pc.transform.translation.y,
            T_pc.transform.translation.z
        ], dtype=float)

        p_m = p_pc + (R_pc @ p_mc)

        # 3) Build a target EE position offset from marker along marker Z axis
        # We approximate marker Z axis direction in planning_frame using marker orientation (q_mc then q_pc).
        # First: marker orientation in planning_frame: q_pm = q_pc * q_mc
        q_pm = quat_mul(q_pc, q_mc)

        # Marker Z axis in its local frame is (0,0,1). Rotate it into planning_frame using q_pm.
        # Convert q_pm to rotation matrix
        x, y, z, w = q_pm
        R_pm = np.array([
            [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
            [2*(x*y + z*w), 1-2*(x*x+z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w),   1-2*(x*x+y*y)]
        ], dtype=float)

        z_axis = R_pm @ np.array([0.0, 0.0, 1.0], dtype=float)

        # --- XY-only translation tracking (keep Z fixed) ---
        p_target = p_m.copy()

        # Mantén la misma altura actual del end-effector
        p_target[2] = p_e[2]

        # Error solo en X,Y
        e_pos = p_target - p_e
        e_pos[2] = 0.0

        v_lin = self.k_lin * e_pos
        v_lin = clamp_norm(v_lin, self.max_lin)


        # 5) Angular velocity command (optional: align EE orientation with marker orientation)
        # Compute orientation error q_err = q_target * inv(q_current)
        # Here we set q_target = q_pm (align EE with marker). You can change this later.
        q_target = q_pm / max(1e-9, np.linalg.norm(q_pm))
        q_e_n = q_e / max(1e-9, np.linalg.norm(q_e))

        q_err = quat_mul(q_target, quat_conj(q_e_n))
        q_err = q_err / max(1e-9, np.linalg.norm(q_err))

        axis, angle = quat_to_axis_angle(q_err)
        w_cmd = self.k_ang * axis * angle
        w_cmd = clamp_norm(w_cmd, self.max_ang)

        # 6) Publish TwistStamped to Servo
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.planning_frame

        msg.twist.linear.x = float(v_lin[0])
        msg.twist.linear.y = float(v_lin[1])
        msg.twist.linear.z = float(v_lin[2])

        msg.twist.angular.x = float(w_cmd[0])
        msg.twist.angular.y = float(w_cmd[1])
        msg.twist.angular.z = float(w_cmd[2])

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoServoBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
