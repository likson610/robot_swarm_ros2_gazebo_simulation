#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped, TwistStamped
from std_msgs.msg import String
from nav_msgs.msg import Odometry
import math
import time
from geometry_msgs.msg import Point

class SwarmAgentNode(Node):
    def __init__(self):
        super().__init__('swarm_agent')
        
        self.declare_parameter('robot_id', 1)
        self.robot_id = self.get_parameter('robot_id').value

        self.declare_parameter('spawn_x', 0.0)
        self.declare_parameter('spawn_y', 0.0)
        self.spawn_x = float(self.get_parameter('spawn_x').value)
        self.spawn_y = float(self.get_parameter('spawn_y').value)
        
        self.current_state = "STOP" 
        self.get_logger().info(f"Agent roju #{self.robot_id} uruchomiony i gotowy!")

        self.create_subscription(String, '/swarm_command', self.command_callback, 10)
        self.create_subscription(Odometry, 'odom', self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)

        self.heartbeat_pub = self.create_publisher(PoseStamped, '/swarm_heartbeat', 10)
        self.create_subscription(PoseStamped, '/swarm_heartbeat', self.heartbeat_callback, 10) 
        self.hb_timer = self.create_timer(0.5, self.heartbeat_loop)

        self.neighbors = {}
        self.my_pose = None
        self.dynamic_rank = 1 

        self.timer = self.create_timer(0.05, self.control_loop)
        self.watchdog_timer = self.create_timer(1.0, self.watchdog_loop)

        self.global_target_x = 0.0
        self.global_target_y = 0.0
        self.create_subscription(Point, '/swarm_target', self.target_callback, 10)

    def heartbeat_loop(self):
        if self.my_pose is None:
            return
            
        hb_msg = PoseStamped()
        hb_msg.header.stamp = self.get_clock().now().to_msg()
        hb_msg.header.frame_id = str(self.robot_id)
        hb_msg.pose = self.my_pose
        self.heartbeat_pub.publish(hb_msg)

    def target_callback(self, msg):
        self.global_target_x = msg.x
        self.global_target_y = msg.y

    def command_callback(self, msg):
        if self.current_state != msg.data:
            self.current_state = msg.data
            self.get_logger().info(f"Rój zmienia stan na: {self.current_state}")

    def odom_callback(self, msg):
        self.my_pose = msg.pose.pose

    def control_loop(self):
        twist = Twist()

        k_a = 1.0 # PRZYCIAGANIE DO CELU
        k_r = 0.8 # ODPYCHANIE OD KOLEGI
        s_d = 0.4 # INFALTION RADIUS

        if self.current_state == "STOP":
            twist.linear.x = 0.0
            twist.angular.z = 0.0

        elif self.current_state == "KOLUMNA":
            spacing = 0.7 
            offset_x = (self.dynamic_rank - 1) * spacing
            
            my_target_x = self.global_target_x - offset_x
            my_target_y = self.global_target_y 

            twist = self.calculate_apf_forces(my_target_x, my_target_y, k_att=k_a, k_rep=k_r, safe_dist=s_d)

        # elif self.current_state == "PARY":
        #     spacing_x = 1.5 
        #     spacing_y = 1.5 

        #     row = (self.dynamic_rank - 1) // 2
        #     col = (self.dynamic_rank - 1) % 2
            
        #     offset_x = row * spacing_x
        #     offset_y = (spacing_y / 2.0) if col == 0 else -(spacing_y / 2.0)
            
        #     my_target_x = self.global_target_x - offset_x
        #     my_target_y = self.global_target_y + offset_y

        #     twist = self.calculate_apf_forces(my_target_x, my_target_y, k_att=k_a, k_rep=k_r, safe_dist=s_d)

        # elif self.current_state == "ROZPROSZENIE":
        #     my_x = self.my_pose.position.x + self.spawn_x
        #     my_y = self.my_pose.position.y + self.spawn_y
        #     twist = self.calculate_apf_forces(my_x, my_y, k_att=0.0, k_rep=2.0, safe_dist=3.0)

        twist_stamped = TwistStamped()
        twist_stamped.header.stamp = self.get_clock().now().to_msg()
        twist_stamped.header.frame_id = f"robo{self.robot_id}/base_link"
        twist_stamped.twist = twist
        
        self.cmd_pub.publish(twist_stamped)

    def heartbeat_callback(self, msg):
        sender_id = int(msg.header.frame_id)
        
        if sender_id == self.robot_id:
            return 
            
        self.neighbors[sender_id] = {
            'x': msg.pose.position.x,
            'y': msg.pose.position.y,
            'last_seen': time.time()
        }
        self.update_dynamic_rank()

    def watchdog_loop(self):
        current_time = time.time()
        dead_robots = []
        
        for n_id, data in self.neighbors.items():
            if current_time - data['last_seen'] > 3.0: 
                dead_robots.append(n_id)
                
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

    def calculate_apf_forces(self, target_x, target_y, k_att=1.0, k_rep=0.8, safe_dist=1.0):
        if self.my_pose is None:
            return Twist()

        my_x = self.my_pose.position.x + self.spawn_x
        my_y = self.my_pose.position.y + self.spawn_y

        K_ATT = k_att      
        K_REP = k_rep     
        SAFE_DIST = safe_dist   
        MAX_SPEED = 0.4   

        dx_goal = target_x - my_x
        dy_goal = target_y - my_y
        dist_goal = math.hypot(dx_goal, dy_goal)
        
        f_x = K_ATT * dx_goal
        f_y = K_ATT * dy_goal

        for n_id, data in self.neighbors.items():
            dx_neigh = my_x - data['x'] 
            dy_neigh = my_y - data['y']
            dist_neigh = math.hypot(dx_neigh, dy_neigh)

            if 0.01 < dist_neigh < SAFE_DIST:
                rep_strength = K_REP * (1.0 / dist_neigh - 1.0 / SAFE_DIST) / (dist_neigh**2)
                f_x += rep_strength * (dx_neigh / dist_neigh)
                f_y += rep_strength * (dy_neigh / dist_neigh)

        twist = Twist()
        
        if dist_goal < 0.1:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            return twist

        target_angle = math.atan2(f_y, f_x)
        current_yaw = self.get_yaw_from_quaternion(self.my_pose.orientation)
        angle_diff = math.atan2(math.sin(target_angle - current_yaw), math.cos(target_angle - current_yaw))
        
        twist.linear.x = min(MAX_SPEED, math.hypot(f_x, f_y) * max(0.0, math.cos(angle_diff)))
        twist.angular.z = 2.0 * angle_diff

        return twist

    def get_yaw_from_quaternion(self, q):
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)
    
def main(args=None):
    rclpy.init(args=args)
    node = SwarmAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()