#!/usr/bin/env python3
import argparse
import math
import os
import threading
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from matplotlib.transforms import Affine2D

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String


LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

ROBOT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]


def parse_pose(elem):
    if elem is None or elem.text is None:
        return 0.0, 0.0, 0.0
    parts = [float(v) for v in elem.text.strip().split()]
    x = parts[0] if len(parts) > 0 else 0.0
    y = parts[1] if len(parts) > 1 else 0.0
    yaw = parts[5] if len(parts) > 5 else 0.0
    return x, y, yaw


def load_sdf_obstacles(sdf_path):
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    obstacles = []

    for model in root.findall(".//world/model"):
        name = model.attrib.get("name", "")
        if name == "ground_plane":
            continue

        mx, my, myaw = parse_pose(model.find("pose"))

        for link in model.findall("link"):
            lx, ly, lyaw = parse_pose(link.find("pose"))
            geom_parent = link.find("collision")
            if geom_parent is None:
                geom_parent = link.find("visual")
            if geom_parent is None:
                continue

            gx, gy, gyaw = parse_pose(geom_parent.find("pose"))
            x = mx + lx + gx
            y = my + ly + gy
            yaw = myaw + lyaw + gyaw

            geometry = geom_parent.find("geometry")
            if geometry is None:
                continue

            box = geometry.find("box")
            if box is not None:
                size_el = box.find("size")
                if size_el is not None and size_el.text:
                    sx, sy, _ = [float(v) for v in size_el.text.strip().split()]
                    obstacles.append({
                        "type": "box",
                        "name": name,
                        "x": x,
                        "y": y,
                        "yaw": yaw,
                        "sx": sx,
                        "sy": sy,
                    })
                continue

            cyl = geometry.find("cylinder")
            if cyl is not None:
                rad_el = cyl.find("radius")
                if rad_el is not None and rad_el.text:
                    obstacles.append({
                        "type": "cylinder",
                        "name": name,
                        "x": x,
                        "y": y,
                        "r": float(rad_el.text.strip()),
                    })

    return obstacles


class SwarmPlotterNode(Node):
    def __init__(self, robot_ids, use_sim_time=True, min_step=0.01):
        params = [Parameter("use_sim_time", Parameter.Type.BOOL, use_sim_time)]
        super().__init__("swarm_trajectory_plotter", parameter_overrides=params)

        self.lock = threading.Lock()
        self.robot_ids = sorted(robot_ids)
        self.min_step = min_step

        self.trajectories = {rid: [] for rid in self.robot_ids}
        self.latest_poses = {}
        self.heartbeats = {}
        self.min_pair_dist = float("inf")

        self.current_state = "STOP"
        self.last_active_state = None
        self.global_target_x = 0.0
        self.global_target_y = 0.0
        self.speed_scale = 1.0
        self.distance_scale = 1.0

        self.create_subscription(String, "/swarm_command", self.command_callback, LATCHED_QOS)
        self.create_subscription(Point, "/swarm_target", self.target_callback, LATCHED_QOS)
        self.create_subscription(String, "/swarm_param", self.param_callback, LATCHED_QOS)
        self.create_subscription(PoseStamped, "/swarm_heartbeat", self.heartbeat_callback, 10)

        for rid in self.robot_ids:
            topic = f"/robo{rid}/odom"
            self.create_subscription(
                Odometry,
                topic,
                lambda msg, r=rid: self.odom_callback(r, msg),
                10,
            )

    def now_sec(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        return t if t > 0.0 else time.monotonic()

    def command_callback(self, msg):
        with self.lock:
            self.current_state = msg.data
            if msg.data != "STOP":
                self.last_active_state = msg.data

    def target_callback(self, msg):
        with self.lock:
            self.global_target_x = float(msg.x)
            self.global_target_y = float(msg.y)

    def param_callback(self, msg):
        if ":" not in msg.data:
            return
        name, raw_val = msg.data.split(":", 1)
        try:
            val = float(raw_val)
        except ValueError:
            return
        with self.lock:
            if name == "predkosc":
                self.speed_scale = max(0.1, min(1.0, val / 100.0))
            elif name == "dystans":
                self.distance_scale = 0.6 + 1.4 * max(0.0, min(1.0, val / 100.0))

    def heartbeat_callback(self, msg):
        try:
            sender_id = int(msg.header.frame_id)
        except ValueError:
            return
        with self.lock:
            self.heartbeats[sender_id] = {
                "x": float(msg.pose.position.x),
                "y": float(msg.pose.position.y),
                "last_seen": time.monotonic(),
            }

    def odom_callback(self, rid, msg):
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        with self.lock:
            self.latest_poses[rid] = (x, y)
            traj = self.trajectories[rid]
            if not traj or math.hypot(x - traj[-1][0], y - traj[-1][1]) >= self.min_step:
                traj.append((x, y))

            ids = list(self.latest_poses.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    p1 = self.latest_poses[ids[i]]
                    p2 = self.latest_poses[ids[j]]
                    d = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if d < self.min_pair_dist:
                        self.min_pair_dist = d

    def reset_trajectories(self):
        with self.lock:
            for rid in self.robot_ids:
                if rid in self.latest_poses:
                    self.trajectories[rid] = [self.latest_poses[rid]]
                else:
                    self.trajectories[rid] = []
            self.min_pair_dist = float("inf")

    def get_snapshot(self):
        now_mono = time.monotonic()
        now_sim = self.now_sec()
        with self.lock:
            active_hb = sorted(
                rid for rid, data in self.heartbeats.items()
                if now_mono - data["last_seen"] <= 3.0
            )
            if active_hb:
                active_ids = active_hb
            else:
                active_ids = sorted(self.latest_poses.keys()) or list(self.robot_ids)

            return {
                "trajectories": {rid: list(pts) for rid, pts in self.trajectories.items()},
                "latest_poses": dict(self.latest_poses),
                "active_ids": active_ids,
                "current_state": self.current_state,
                "last_active_state": self.last_active_state,
                "gx": self.global_target_x,
                "gy": self.global_target_y,
                "speed_scale": self.speed_scale,
                "distance_scale": self.distance_scale,
                "min_pair_dist": self.min_pair_dist,
                "now_sim": now_sim,
            }


def compute_robot_targets(snapshot):
    state = snapshot["current_state"]
    if state == "STOP" and snapshot["last_active_state"] is not None:
        state = snapshot["last_active_state"]

    active_ids = snapshot["active_ids"]
    gx = snapshot["gx"]
    gy = snapshot["gy"]
    d_scale = snapshot["distance_scale"]
    s_scale = snapshot["speed_scale"]
    poses = snapshot["latest_poses"]
    targets = {}

    for rank_idx, rid in enumerate(active_ids, start=1):
        if state == "KOLUMNA":
            spacing = 0.7 * d_scale
            tx = gx - (rank_idx - 1) * spacing
            ty = gy
            targets[rid] = (tx, ty)

        elif state == "PARY":
            spacing_x = 1.5 * d_scale
            spacing_y = 1.5 * d_scale
            row = (rank_idx - 1) // 2
            col = (rank_idx - 1) % 2
            offset_x = row * spacing_x
            offset_y = (spacing_y / 2.0) if col == 0 else -(spacing_y / 2.0)
            targets[rid] = (gx - offset_x, gy + offset_y)

        elif state == "KOLO":
            total_robots = len(active_ids)
            radius = 1.2 * d_scale
            base_angle = 2.0 * math.pi * (rank_idx - 1) / total_robots
            angle = base_angle + 0.25 * s_scale * snapshot["now_sim"]
            targets[rid] = (gx + radius * math.cos(angle), gy + radius * math.sin(angle))

        elif state == "FOLLOW":
            if rank_idx == 1:
                targets[rid] = (gx, gy)
            else:
                leader_id = active_ids[rank_idx - 2]
                if leader_id in poses and rid in poses:
                    lx, ly = poses[leader_id]
                    rx, ry = poses[rid]
                    dx, dy = rx - lx, ry - ly
                    dist = math.hypot(dx, dy)
                    follow_dist = 0.6 * d_scale
                    if dist > 0.01:
                        targets[rid] = (lx + (dx / dist) * follow_dist, ly + (dy / dist) * follow_dist)
                    else:
                        targets[rid] = (lx, ly)
                else:
                    targets[rid] = (gx, gy)

    return state, targets


def path_length(pts):
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return total


def save_plot(obstacles, snapshot, out_path, custom_title=None):
    state_used, targets = compute_robot_targets(snapshot)
    trajectories = snapshot["trajectories"]
    latest_poses = snapshot["latest_poses"]

    fig, ax = plt.subplots(figsize=(9.5, 7.5))

    xs_bound, ys_bound = [], []
    for obs in obstacles:
        is_wall = "wall" in obs["name"] and obs["name"] != "obs10_wall"
        face = "#4a4a4a" if is_wall else "#9e9e9e"
        edge = "#222222"

        if obs["type"] == "box":
            sx, sy = obs["sx"], obs["sy"]
            rect = Rectangle(
                (-sx / 2.0, -sy / 2.0),
                sx,
                sy,
                facecolor=face,
                edgecolor=edge,
                linewidth=1.0,
                zorder=2,
            )
            trans = Affine2D().rotate(obs["yaw"]).translate(obs["x"], obs["y"]) + ax.transData
            rect.set_transform(trans)
            ax.add_patch(rect)
            xs_bound.extend([obs["x"] - sx / 2.0, obs["x"] + sx / 2.0])
            ys_bound.extend([obs["y"] - sy / 2.0, obs["y"] + sy / 2.0])

        elif obs["type"] == "cylinder":
            circ = Circle(
                (obs["x"], obs["y"]),
                obs["r"],
                facecolor=face,
                edgecolor=edge,
                linewidth=1.0,
                zorder=2,
            )
            ax.add_patch(circ)
            xs_bound.extend([obs["x"] - obs["r"], obs["x"] + obs["r"]])
            ys_bound.extend([obs["y"] - obs["r"], obs["y"] + obs["r"]])

    if state_used == "KOLO":
        orbit = Circle(
            (snapshot["gx"], snapshot["gy"]),
            1.2 * snapshot["distance_scale"],
            fill=False,
            edgecolor="red",
            linestyle="--",
            linewidth=1.1,
            alpha=0.6,
            zorder=4,
        )
        ax.add_patch(orbit)

    legend_handles = [
        Patch(facecolor="#9e9e9e", edgecolor="#222222", label="Przeszkody stałe"),
    ]

    for idx, rid in enumerate(sorted(trajectories.keys())):
        pts = trajectories[rid]
        color = ROBOT_COLORS[idx % len(ROBOT_COLORS)]
        if not pts:
            continue

        px = [p[0] for p in pts]
        py = [p[1] for p in pts]

        ax.plot(px, py, color=color, linewidth=2.0, zorder=5)
        ax.scatter(
            px[0], py[0],
            s=55, facecolors="white", edgecolors=color, linewidths=2.0, marker="o", zorder=7
        )
        ax.scatter(
            px[-1], py[-1],
            s=65, color=color, edgecolors="black", linewidths=0.8, marker="s", zorder=8
        )
        ax.annotate(
            f"R{rid}",
            (px[-1], py[-1]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=9,
        )

        legend_handles.append(
            Line2D([0], [0], color=color, lw=2.2, label=f"Trajektoria robota {rid}")
        )

    for rid, (tx, ty) in sorted(targets.items()):
        ax.scatter(
            tx, ty,
            s=95, color="red", marker="x", linewidths=2.2, zorder=10
        )
        ax.annotate(
            f"C{rid}",
            (tx, ty),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8.5,
            fontweight="bold",
            color="red",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=11,
        )

    legend_handles.extend([
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#333333", markeredgewidth=1.8, markersize=7, label="Punkt startowy"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#333333",
               markeredgecolor="black", markersize=7, label="Pozycja końcowa (R1–Rn)"),
        Line2D([0], [0], marker="x", color="red", linestyle="none",
               markeredgewidth=2.2, markersize=8, label="Cel robota (C1–Cn)"),
    ])

    if xs_bound and ys_bound:
        pad = 0.5
        ax.set_xlim(min(xs_bound) - pad, max(xs_bound) + pad)
        ax.set_ylim(min(ys_bound) - pad, max(ys_bound) + pad)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_xlabel("X [m]", fontsize=11)
    ax.set_ylabel("Y [m]", fontsize=11)

    if custom_title:
        ax.set_title(custom_title, fontsize=12, fontweight="bold")
    else:
        ax.set_title(
            f"Trajektorie roju (rzut 2D) — tryb: {state_used}, "
            f"cel globalny: ({snapshot['gx']:.1f}, {snapshot['gy']:.1f})",
            fontsize=11.5,
            fontweight="bold",
        )

    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        framealpha=0.95,
        fontsize=9,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[ZAPISANO] {out_path}")
    print(f"Tryb na wykresie: {state_used} (bieżący: {snapshot['current_state']})")
    if snapshot["min_pair_dist"] < float("inf"):
        print(f"Minimalna odległość między robotami w trakcie próby: {snapshot['min_pair_dist']:.3f} m")
    for rid in sorted(trajectories.keys()):
        pts = trajectories[rid]
        if not pts:
            print(f"  Robot {rid}: brak danych odometrii")
            continue
        dist_traveled = path_length(pts)
        ex, ey = latest_poses.get(rid, pts[-1])
        err_str = ""
        if rid in targets:
            tx, ty = targets[rid]
            err = math.hypot(ex - tx, ey - ty)
            err_str = f" | cel C{rid}=({tx:.2f}, {ty:.2f}) | błąd końcowy={err:.3f} m"
        print(f"  Robot {rid}: droga={dist_traveled:.2f} m | koniec=({ex:.2f}, {ey:.2f}){err_str}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Rysowanie trajektorii 2D roju na mapie SDF Gazebo.")
    parser.add_argument("--sdf", required=True, help="Ścieżka do pliku .sdf z mapą Gazebo")
    parser.add_argument("--robots", type=int, default=4, help="Liczba robotów (domyślnie 4: robo1..robo4)")
    parser.add_argument("--out-dir", default="wykresy_trajektorii", help="Katalog zapisu wykresów")
    parser.add_argument("--no-sim-time", action="store_true", help="Wyłącz use_sim_time")
    args = parser.parse_args()

    if not os.path.isfile(args.sdf):
        print(f"Nie znaleziono pliku mapy SDF: {args.sdf}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    obstacles = load_sdf_obstacles(args.sdf)
    print(f"Wczytano {len(obstacles)} przeszkód z pliku: {args.sdf}")

    rclpy.init()
    robot_ids = list(range(1, args.robots + 1))
    node = SwarmPlotterNode(robot_ids=robot_ids, use_sim_time=not args.no_sim_time)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print("Nasłuchiwanie odometrii i komend ROS 2 aktywne.")
    print("Komendy w terminalu:")
    print("  save                  -> zapisuje wykres z automatyczną nazwą")
    print("  save nazwa_pliku      -> zapisuje wykres jako nazwa_pliku.png")
    print("  reset                 -> czyści zapisane ścieżki (nowa próba)")
    print("  status                -> wyświetla bieżący stan i liczbę punktów")
    print("  quit                  -> kończy program\n")

    try:
        while rclpy.ok():
            raw = input("> ").strip()
            if not raw:
                continue

            parts = raw.split(maxsplit=2)
            cmd = parts[0].lower()

            if cmd == "save":
                snap = node.get_snapshot()
                if len(parts) >= 2:
                    fname = parts[1]
                    if not fname.endswith(".png"):
                        fname += ".png"
                else:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    st = snap["current_state"].lower()
                    fname = f"trajektoria_{st}_{stamp}.png"

                title = parts[2] if len(parts) == 3 else None
                out_path = os.path.join(args.out_dir, fname)
                save_plot(obstacles, snap, out_path, custom_title=title)

            elif cmd == "reset":
                node.reset_trajectories()
                print("Wyczyszczono ścieżki robotów.\n")

            elif cmd == "status":
                snap = node.get_snapshot()
                print(
                    f"Stan: {snap['current_state']} | "
                    f"Cel: ({snap['gx']:.2f}, {snap['gy']:.2f}) | "
                    f"Aktywne ID: {snap['active_ids']} | "
                    f"Skala prędkości: {snap['speed_scale']:.2f}, dystansu: {snap['distance_scale']:.2f}"
                )
                for rid, pts in sorted(snap["trajectories"].items()):
                    print(f"  robo{rid}: {len(pts)} punktów")
                print()

            elif cmd in ("quit", "exit", "q"):
                break
            else:
                print("Nieznana komenda. Użyj: save [nazwa] [tytul], reset, status, quit.")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()