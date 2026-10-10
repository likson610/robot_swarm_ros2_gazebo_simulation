import os
from pathlib import Path
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.substitutions import Command, LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    robot_description_dir = get_package_share_directory("robot_description")

    model_arg = DeclareLaunchArgument(
        name="model",
        default_value=os.path.join(robot_description_dir, "urdf", "robo.urdf.xacro"),
        description="Absolute path to robot urdf file",
    )

    gazebo_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[str(Path(robot_description_dir).parent.resolve())],
    )

    world_file = os.path.join(robot_description_dir, "worlds", "empty_sensors.sdf")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch"),
            "/gz_sim.launch.py",
        ]),
        launch_arguments=[("gz_args", [" -v 4", " -r ", world_file])],
    )

    robots = [
        {"name": "robo1", "x": "0.0", "y": "0.0"},
        {"name": "robo2", "x": "0.0", "y": "-0.5"},
        {"name": "robo3", "x": "0.0", "y": "-1.0"},
        {"name": "robo4", "x": "0.0", "y": "-1.5"},
    ]

    bridge_args = ["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
    bridge_remaps = []
    for robot in robots:
        n = robot["name"]
        bridge_args += [
            f"/model/{n}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            f"/model/{n}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            f"/{n}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        ]
        bridge_remaps += [
            (f"/model/{n}/cmd_vel", f"/{n}/cmd_vel"),
            (f"/model/{n}/odometry", f"/{n}/odom"),
        ]

    gz_ros2_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_args,
        remappings=bridge_remaps,
        output="screen",
    )

    robot_nodes = []

    for robot in robots:
        n = robot["name"]

        robot_description = ParameterValue(
            Command(["xacro ", LaunchConfiguration("model"), " namespace:=", n]),
            value_type=str,
        )

        rsp_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=n,
            parameters=[{
                "robot_description": robot_description,
                "use_sim_time": True,
                "frame_prefix": f"{n}/",
            }],
        )

        spawn_node = Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-topic", f"/{n}/robot_description",
                "-name", n,
                "-x", robot["x"],
                "-y", robot["y"],
                "-z", "0.002",
            ],
        )

        swarm_agent_node = Node(
            package="swarm_controller",
            executable="swarm_agent.py",
            namespace=n,
            name="swarm_agent",
            parameters=[{
                "robot_id": int(n.replace("robo", "")),
                "use_sim_time": True,
            }],
            output="screen",
        )

        robot_nodes.extend([rsp_node, spawn_node, swarm_agent_node])

    return LaunchDescription([
        model_arg,
        gazebo_resource_path,
        gazebo,
        gz_ros2_bridge,
    ] + robot_nodes)