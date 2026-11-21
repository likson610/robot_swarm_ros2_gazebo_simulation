#!/usr/bin/env python3
import math
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import Point
from std_msgs.msg import String
from nav_msgs.msg import Odometry


ROBOT_NAMES = ["robo1", "robo2", "robo3", "robo4"]
COMMANDS = ["STOP", "KOLUMNA", "PARY", "ROZPROSZENIE", "SCALANIE"]
COMMANDS_WITH_TARGET = {"KOLUMNA", "PARY"}
DEFAULT_X = "3.0"
DEFAULT_Y = "0.0"

LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class SwarmGuiNode(Node):
    def __init__(self):
        super().__init__("swarm_gui")
        self.target_pub = self.create_publisher(Point, "/swarm_target", LATCHED_QOS)
        self.command_pub = self.create_publisher(String, "/swarm_command", LATCHED_QOS)

        self.poses = {}
        for name in ROBOT_NAMES:
            self.create_subscription(
                Odometry, f"/{name}/odom",
                lambda msg, n=name: self.odom_callback(n, msg), 10)

    def odom_callback(self, name, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.poses[name] = (p.x, p.y, yaw)

    def send_target(self, x, y):
        msg = Point()
        msg.x = float(x)
        msg.y = float(y)
        msg.z = 0.0
        self.target_pub.publish(msg)

    def send_command(self, command):
        msg = String()
        msg.data = command
        self.command_pub.publish(msg)


class SwarmGui:
    def __init__(self, root, node, executor):
        self.root = root
        self.node = node
        self.executor = executor

        root.title("Sterowanie rojem")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        main = ttk.Frame(root, padding=10)
        main.grid(row=0, column=0)

        target_box = ttk.LabelFrame(main, text="Cel roju (układ świata) [m]", padding=8)
        target_box.grid(row=0, column=0, sticky="ew")

        ttk.Label(target_box, text="X:").grid(row=0, column=0, padx=(0, 4))
        self.x_var = tk.StringVar(value=DEFAULT_X)
        x_entry = ttk.Entry(target_box, textvariable=self.x_var, width=8)
        x_entry.grid(row=0, column=1, padx=(0, 12))

        ttk.Label(target_box, text="Y:").grid(row=0, column=2, padx=(0, 4))
        self.y_var = tk.StringVar(value=DEFAULT_Y)
        y_entry = ttk.Entry(target_box, textvariable=self.y_var, width=8)
        y_entry.grid(row=0, column=3, padx=(0, 12))

        ttk.Button(target_box, text="Wyślij cel", command=self.on_send_target)\
            .grid(row=0, column=4)

        x_entry.bind("<Return>", lambda e: self.on_send_target())
        y_entry.bind("<Return>", lambda e: self.on_send_target())

        cmd_box = ttk.LabelFrame(main, text="Komenda roju", padding=8)
        cmd_box.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        for i, cmd in enumerate(COMMANDS):
            btn = ttk.Button(cmd_box, text=cmd, width=14,
                             command=lambda c=cmd: self.on_command(c))
            if i == len(COMMANDS) - 1 and len(COMMANDS) % 2 == 1:
                btn.grid(row=i // 2, column=0, columnspan=2, sticky="ew", padx=3, pady=3)
            else:
                btn.grid(row=i // 2, column=i % 2, padx=3, pady=3)

        self.with_target_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            cmd_box,
            text="Przy KOLUMNA / PARY wyślij też cel z pól X, Y",
            variable=self.with_target_var,
        ).grid(row=(len(COMMANDS) + 1) // 2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        status_box = ttk.LabelFrame(main, text="Status", padding=8)
        status_box.grid(row=2, column=0, sticky="ew", pady=(10, 0))

        self.last_cmd_var = tk.StringVar(value="Ostatnia komenda: -")
        self.last_target_var = tk.StringVar(value="Ostatni cel: -")
        self.msg_var = tk.StringVar(value="")
        ttk.Label(status_box, textvariable=self.last_cmd_var).grid(row=0, column=0, sticky="w")
        ttk.Label(status_box, textvariable=self.last_target_var).grid(row=1, column=0, sticky="w")
        self.msg_label = ttk.Label(status_box, textvariable=self.msg_var, foreground="red")
        self.msg_label.grid(row=2, column=0, sticky="w")

        pos_box = ttk.LabelFrame(main, text="Pozycje robotów (odometria)", padding=8)
        pos_box.grid(row=3, column=0, sticky="ew", pady=(10, 0))

        self.pos_vars = {}
        for i, name in enumerate(ROBOT_NAMES):
            ttk.Label(pos_box, text=f"{name}:", width=7).grid(row=i, column=0, sticky="w")
            var = tk.StringVar(value="brak danych")
            ttk.Label(pos_box, textvariable=var, font=("TkFixedFont", 10))\
                .grid(row=i, column=1, sticky="w")
            self.pos_vars[name] = var

        self.spin_ros()
        self.refresh_positions()

    def read_target(self):
        try:
            x = float(self.x_var.get().replace(",", ".").strip())
            y = float(self.y_var.get().replace(",", ".").strip())
        except ValueError:
            self.msg_var.set("Błąd: X i Y muszą być liczbami.")
            return None
        self.msg_var.set("")
        return x, y

    def on_send_target(self):
        target = self.read_target()
        if target is None:
            return
        self.node.send_target(*target)
        self.last_target_var.set(f"Ostatni cel: x = {target[0]:.2f}, y = {target[1]:.2f}")

    def on_command(self, command):
        if command in COMMANDS_WITH_TARGET and self.with_target_var.get():
            target = self.read_target()
            if target is None:
                return
            self.node.send_target(*target)
            self.last_target_var.set(f"Ostatni cel: x = {target[0]:.2f}, y = {target[1]:.2f}")

        self.node.send_command(command)
        self.last_cmd_var.set(f"Ostatnia komenda: {command}")

    def spin_ros(self):
        self.executor.spin_once(timeout_sec=0.0)
        self.root.after(20, self.spin_ros)

    def refresh_positions(self):
        for name, var in self.pos_vars.items():
            pose = self.node.poses.get(name)
            if pose is None:
                var.set("brak danych")
            else:
                x, y, yaw = pose
                var.set(f"x={x:6.2f}  y={y:6.2f}  yaw={math.degrees(yaw):7.1f}°")
        self.root.after(200, self.refresh_positions)

    def on_close(self):
        self.root.destroy()


def main():
    rclpy.init()
    node = SwarmGuiNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    root = tk.Tk()
    SwarmGui(root, node, executor)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()