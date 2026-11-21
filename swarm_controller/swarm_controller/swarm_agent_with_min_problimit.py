#!/usr/bin/env python3
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data

from geometry_msgs.msg import Twist, PoseStamped, Point
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


class SwarmAgentNode(Node):
    MAX_SPEED = 0.4
    MAX_OMEGA = 2.0
    K_YAW = 2.0
    F_DEADZONE = 0.05

    ROBOT_RADIUS = 0.10

    F_ATT_MAX = 1.0

    LIDAR_MOUNT_X = 0.0
    OBS_INFLUENCE = 0.5
    K_OBS = 0.03
    F_OBS_MAX = 3.0
    KNOWN_ROBOT_MARGIN = 0.10
    SCAN_TIMEOUT = 0.5

    HIST_CELL = 0.20
    HIST_RATE = 1.0
    K_HIST = 0.02
    HIST_RADIUS = 0.8
    HIST_RHO_MIN = 0.10
    F_HIST_MAX = 1.0
    HIST_GOAL_TOL = 0.30
    HIST_DECAY_TAU = 0.0
    HIST_SWIRL_DEG = 45.0
    HIST_PROGRESS_EPS = 0.10
    HIST_GIVEUP_TIME = 20.0

    def __init__(self):
        super().__init__('swarm_agent')

        self.declare_parameter('robot_id', 1)
        self.robot_id = self.get_parameter('robot_id').value
        self.declare_parameter('debug_forces', False)
        self.debug_forces = self.get_parameter('debug_forces').value

        self.current_state = "STOP"
        self.get_logger().info(f"Agent roju #{self.robot_id} uruchomiony i gotowy!")

        self.neighbors = {}
        self.my_pose = None
        self.dynamic_rank = 1
        self.global_target_x = 0.0
        self.global_target_y = 0.0
        self.speed_scale = 1.0
        self.distance_scale = 1.0

        self.obstacles = []
        self.obstacles_stamp = None

        self.visited = {}
        self.last_hist_time = None
        self.hist_target = None
        self.hist_best_dist = None
        self.hist_stall = 0.0
        self.hist_given_up = False

        self.create_subscription(String, '/swarm_command', self.command_callback, LATCHED_QOS)
        self.create_subscription(Point, '/swarm_target', self.target_callback, LATCHED_QOS)
        self.create_subscription(String, '/swarm_param', self.param_callback, LATCHED_QOS)
        self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
        self.create_subscription(LaserScan, 'scan', self.scan_callback, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.heartbeat_pub = self.create_publisher(PoseStamped, '/swarm_heartbeat', 10)
        self.create_subscription(PoseStamped, '/swarm_heartbeat', self.heartbeat_callback, 10)
        self.hb_timer = self.create_timer(0.1, self.heartbeat_loop)

        self.timer = self.create_timer(0.05, self.control_loop)
        self.watchdog_timer = self.create_timer(1.0, self.watchdog_loop)

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def target_callback(self, msg):
        if abs(msg.x - self.global_target_x) > 1e-6 or abs(msg.y - self.global_target_y) > 1e-6:
            self.reset_history()
        self.global_target_x = msg.x
        self.global_target_y = msg.y

    def command_callback(self, msg):
        if self.current_state != msg.data:
            self.current_state = msg.data
            self.reset_history()
            self.get_logger().info(f"Rój zmienia stan na: {self.current_state}")

    def param_callback(self, msg):
        if ':' not in msg.data:
            return
        name, raw_val = msg.data.split(':', 1)
        try:
            val = float(raw_val)
        except ValueError:
            return
        if name == 'predkosc':
            self.speed_scale = max(0.1, min(1.0, val / 100.0))
            self.get_logger().info(f"Zmiana predkosci na {int(self.speed_scale * 100)}%")
        elif name == 'dystans':
            self.distance_scale = 0.6 + 1.4 * max(0.0, min(1.0, val / 100.0))
            self.get_logger().info(f"Zmiana skali dystansu na {self.distance_scale:.2f}")

    def odom_callback(self, msg):
        self.my_pose = msg.pose.pose

    def heartbeat_loop(self):
        if self.my_pose is None:
            return

        hb_msg = PoseStamped()
        hb_msg.header.stamp = self.get_clock().now().to_msg()
        hb_msg.header.frame_id = str(self.robot_id)
        hb_msg.pose = self.my_pose
        self.heartbeat_pub.publish(hb_msg)

    def heartbeat_callback(self, msg):
        sender_id = int(msg.header.frame_id)
        if sender_id == self.robot_id:
            return

        self.neighbors[sender_id] = {
            'x': msg.pose.position.x,
            'y': msg.pose.position.y,
            'last_seen': self.now_sec(),
        }
        self.update_dynamic_rank()

    def watchdog_loop(self):
        now = self.now_sec()
        dead_robots = [n_id for n_id, d in self.neighbors.items()
                       if now - d['last_seen'] > 3.0]

        for n_id in dead_robots:
            del self.neighbors[n_id]
            self.get_logger().warn(f"Robot {n_id} uległ awarii! Usuwam z rejestru.")

        if dead_robots:
            self.update_dynamic_rank()

    def update_dynamic_rank(self):
        active_ids = list(self.neighbors.keys())
        active_ids.append(self.robot_id)
        active_ids.sort()
        self.dynamic_rank = active_ids.index(self.robot_id) + 1

    def control_loop(self):
        if self.my_pose is None:
            return

        twist = Twist()

        k_a = 1.0
        k_r = 0.8
        s_d = 0.4 * self.distance_scale

        if self.current_state == "STOP":
            pass

        elif self.current_state == "KOLUMNA":
            spacing = 0.7 * self.distance_scale
            offset_x = (self.dynamic_rank - 1) * spacing

            my_target_x = self.global_target_x - offset_x
            my_target_y = self.global_target_y

            twist = self.calculate_apf_forces(my_target_x, my_target_y,
                                              k_att=k_a, k_rep=k_r, safe_dist=s_d,
                                              use_history=True)

        elif self.current_state == "PARY":
            spacing_x = 1.5 * self.distance_scale
            spacing_y = 1.5 * self.distance_scale

            row = (self.dynamic_rank - 1) // 2
            col = (self.dynamic_rank - 1) % 2

            offset_x = row * spacing_x
            offset_y = (spacing_y / 2.0) if col == 0 else -(spacing_y / 2.0)

            my_target_x = self.global_target_x - offset_x
            my_target_y = self.global_target_y + offset_y

            twist = self.calculate_apf_forces(my_target_x, my_target_y,
                                              k_att=k_a, k_rep=k_r, safe_dist=s_d,
                                              use_history=True)

        elif self.current_state == "KOLO":
            total_robots = len(self.neighbors) + 1
            radius = 1.2 * self.distance_scale
            base_angle = 2.0 * math.pi * (self.dynamic_rank - 1) / total_robots
            angle = base_angle + 0.25 * self.speed_scale * self.now_sec()

            my_target_x = self.global_target_x + radius * math.cos(angle)
            my_target_y = self.global_target_y + radius * math.sin(angle)

            twist = self.calculate_apf_forces(my_target_x, my_target_y,
                                              k_att=k_a, k_rep=k_r, safe_dist=s_d)

        elif self.current_state == "FOLLOW":
            if self.dynamic_rank == 1:
                my_target_x = self.global_target_x
                my_target_y = self.global_target_y
            else:
                active_ids = sorted(list(self.neighbors.keys()) + [self.robot_id])
                leader_id = active_ids[self.dynamic_rank - 2]
                leader = self.neighbors.get(leader_id)
                if leader is None:
                    my_target_x = self.global_target_x
                    my_target_y = self.global_target_y
                else:
                    follow_dist = 0.6 * self.distance_scale
                    dx = self.my_pose.position.x - leader['x']
                    dy = self.my_pose.position.y - leader['y']
                    dist = math.hypot(dx, dy)
                    if dist > 0.01:
                        my_target_x = leader['x'] + (dx / dist) * follow_dist
                        my_target_y = leader['y'] + (dy / dist) * follow_dist
                    else:
                        my_target_x = leader['x']
                        my_target_y = leader['y']

            twist = self.calculate_apf_forces(my_target_x, my_target_y,
                                              k_att=k_a, k_rep=k_r, safe_dist=s_d,
                                              use_history=True)

        elif self.current_state == "ROZPROSZENIE":
            twist = self.calculate_apf_forces(0.0, 0.0,
                                              k_att=0.0, k_rep=2.0, safe_dist=3.0 * self.distance_scale)

        self.cmd_pub.publish(twist)

    def scan_callback(self, msg):
        if self.my_pose is None:
            return

        yaw = self.get_yaw_from_quaternion(self.my_pose.orientation)
        sx = self.my_pose.position.x + self.LIDAR_MOUNT_X * math.cos(yaw)
        sy = self.my_pose.position.y + self.LIDAR_MOUNT_X * math.sin(yaw)

        max_r = min(msg.range_max, self.OBS_INFLUENCE + self.ROBOT_RADIUS + 0.5)

        points = []
        for i, r in enumerate(msg.ranges):
            if not math.isfinite(r) or r < msg.range_min or r > max_r:
                continue
            a = yaw + msg.angle_min + i * msg.angle_increment
            ox = sx + r * math.cos(a)
            oy = sy + r * math.sin(a)

            if self.is_known_robot(ox, oy):
                continue

            points.append((ox, oy, msg.angle_increment))

        self.obstacles = points
        self.obstacles_stamp = self.now_sec()

    def is_known_robot(self, ox, oy):
        limit = self.ROBOT_RADIUS + self.KNOWN_ROBOT_MARGIN
        for data in self.neighbors.values():
            if math.hypot(ox - data['x'], oy - data['y']) < limit:
                return True
        return False

    def attractive_force(self, my_x, my_y, target_x, target_y, k_att):
        f_x = k_att * (target_x - my_x)
        f_y = k_att * (target_y - my_y)
        mag = math.hypot(f_x, f_y)
        if mag > self.F_ATT_MAX:
            f_x *= self.F_ATT_MAX / mag
            f_y *= self.F_ATT_MAX / mag
        return f_x, f_y

    def repulsion_from_robots(self, my_x, my_y, k_rep, safe_dist):
        f_x = f_y = 0.0
        for data in self.neighbors.values():
            dx = my_x - data['x']
            dy = my_y - data['y']
            d = math.hypot(dx, dy)
            if 0.01 < d < safe_dist:
                strength = k_rep * (1.0 / d - 1.0 / safe_dist) / (d ** 2)
                f_x += strength * dx / d
                f_y += strength * dy / d
        return f_x, f_y

    def repulsion_from_lidar(self, my_x, my_y):
        if self.obstacles_stamp is None or self.now_sec() - self.obstacles_stamp > self.SCAN_TIMEOUT:
            return 0.0, 0.0

        f_x = f_y = 0.0
        for ox, oy, weight in self.obstacles:
            dx = my_x - ox
            dy = my_y - oy
            d = math.hypot(dx, dy)
            if d < 0.01:
                continue
            clearance = max(d - self.ROBOT_RADIUS, 0.02)
            if clearance >= self.OBS_INFLUENCE:
                continue
            strength = (self.K_OBS * weight
                        * (1.0 / clearance - 1.0 / self.OBS_INFLUENCE) / (clearance ** 2))
            f_x += strength * dx / d
            f_y += strength * dy / d

        mag = math.hypot(f_x, f_y)
        if mag > self.F_OBS_MAX:
            f_x *= self.F_OBS_MAX / mag
            f_y *= self.F_OBS_MAX / mag
        return f_x, f_y

    def reset_history(self):
        self.visited = {}
        self.last_hist_time = None
        self.hist_target = None
        self.hist_best_dist = None
        self.hist_stall = 0.0
        self.hist_given_up = False

    def update_history(self, my_x, my_y, accumulate):
        now = self.now_sec()
        dt = 0.0 if self.last_hist_time is None else min(max(now - self.last_hist_time, 0.0), 0.2)
        self.last_hist_time = now

        if self.HIST_DECAY_TAU > 0.0 and self.visited:
            factor = math.exp(-dt / self.HIST_DECAY_TAU)
            for key in list(self.visited.keys()):
                self.visited[key] *= factor
                if self.visited[key] < 1e-4:
                    del self.visited[key]

        if accumulate and dt > 0.0:
            key = (math.floor(my_x / self.HIST_CELL), math.floor(my_y / self.HIST_CELL))
            self.visited[key] = self.visited.get(key, 0.0) + self.HIST_RATE * dt

        return dt

    def track_progress(self, target_x, target_y, dist_goal, dt, away_from_goal):
        moved_target = (self.hist_target is None or
                        math.hypot(target_x - self.hist_target[0], target_y - self.hist_target[1]) > 0.05)
        if moved_target:
            self.hist_target = (target_x, target_y)
            self.hist_best_dist = dist_goal
            self.hist_stall = 0.0
            return

        if dist_goal < self.hist_best_dist - self.HIST_PROGRESS_EPS:
            self.hist_best_dist = dist_goal
            self.hist_stall = 0.0
        elif away_from_goal:
            self.hist_stall += dt
            if self.hist_stall > self.HIST_GIVEUP_TIME:
                self.hist_given_up = True
                self.visited = {}
                self.get_logger().warn(
                    f"Robot {self.robot_id}: brak postępu do celu przez {self.HIST_GIVEUP_TIME:.0f} s, "
                    f"cel prawdopodobnie zablokowany. Wyłączam historię i zatrzymuję się przy przeszkodzie.")

    def repulsion_from_history(self, my_x, my_y):
        if not self.visited:
            return 0.0, 0.0

        yaw = self.get_yaw_from_quaternion(self.my_pose.orientation)
        swirl = math.radians(self.HIST_SWIRL_DEG)
        cos_s, sin_s = math.cos(swirl), math.sin(swirl)
        span = int(math.ceil(self.HIST_RADIUS / self.HIST_CELL))
        ix0 = math.floor(my_x / self.HIST_CELL)
        iy0 = math.floor(my_y / self.HIST_CELL)

        f_x = f_y = 0.0
        for ix in range(ix0 - span, ix0 + span + 1):
            for iy in range(iy0 - span, iy0 + span + 1):
                c = self.visited.get((ix, iy))
                if c is None:
                    continue
                dx = my_x - (ix + 0.5) * self.HIST_CELL
                dy = my_y - (iy + 0.5) * self.HIST_CELL
                rho = math.hypot(dx, dy)
                if rho > self.HIST_RADIUS:
                    continue
                if rho < 1e-3:
                    ux, uy = -math.sin(yaw), math.cos(yaw)
                else:
                    ux, uy = dx / rho, dy / rho
                if swirl != 0.0:
                    ux, uy = ux * cos_s - uy * sin_s, ux * sin_s + uy * cos_s
                strength = self.K_HIST * c / (max(rho, self.HIST_RHO_MIN) ** 2)
                f_x += strength * ux
                f_y += strength * uy

        mag = math.hypot(f_x, f_y)
        if mag > self.F_HIST_MAX:
            f_x *= self.F_HIST_MAX / mag
            f_y *= self.F_HIST_MAX / mag
        return f_x, f_y

    def calculate_apf_forces(self, target_x, target_y, k_att=1.0, k_rep=0.8, safe_dist=1.0,
                             use_history=False):
        my_x = self.my_pose.position.x
        my_y = self.my_pose.position.y

        fa_x, fa_y = self.attractive_force(my_x, my_y, target_x, target_y, k_att)
        fr_x, fr_y = self.repulsion_from_robots(my_x, my_y, k_rep, safe_dist)
        fo_x, fo_y = self.repulsion_from_lidar(my_x, my_y)

        fh_x = fh_y = 0.0
        if use_history and not self.hist_given_up:
            dist_goal = math.hypot(target_x - my_x, target_y - my_y)
            away_from_goal = dist_goal > self.HIST_GOAL_TOL
            dt = self.update_history(my_x, my_y, accumulate=away_from_goal)
            self.track_progress(target_x, target_y, dist_goal, dt, away_from_goal)
            if away_from_goal and not self.hist_given_up:
                fh_x, fh_y = self.repulsion_from_history(my_x, my_y)

        f_x = fa_x + fr_x + fo_x + fh_x
        f_y = fa_y + fr_y + fo_y + fh_y
        f_mag = math.hypot(f_x, f_y)

        if self.debug_forces:
            self.get_logger().info(
                f"|F_att|={math.hypot(fa_x, fa_y):.2f} |F_rob|={math.hypot(fr_x, fr_y):.2f} "
                f"|F_lidar|={math.hypot(fo_x, fo_y):.2f} |F_hist|={math.hypot(fh_x, fh_y):.2f} "
                f"-> |F|={f_mag:.2f}  "
                f"(punktów lidaru: {len(self.obstacles)}, komórek historii: {len(self.visited)})",
                throttle_duration_sec=1.0)

        twist = Twist()
        if f_mag < self.F_DEADZONE:
            return twist

        target_angle = math.atan2(f_y, f_x)
        current_yaw = self.get_yaw_from_quaternion(self.my_pose.orientation)
        angle_diff = math.atan2(math.sin(target_angle - current_yaw),
                                math.cos(target_angle - current_yaw))

        max_speed = self.MAX_SPEED * self.speed_scale
        twist.linear.x = min(max_speed, f_mag * max(0.0, math.cos(angle_diff)))
        twist.angular.z = max(-self.MAX_OMEGA, min(self.MAX_OMEGA, self.K_YAW * angle_diff))
        return twist

    @staticmethod
    def get_yaw_from_quaternion(q):
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def stop_robot(self):
        try:
            self.cmd_pub.publish(Twist())
            time.sleep(0.1)
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = SwarmAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()