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

    model_arg = DeclareLaunchArgument(name="model", default_value=os.path.join(
                                        robot_description_dir, "urdf", "robo.urdf.xacro"
                                        ),
                                      description="Absolute path to robot urdf file"
    )

    gazebo_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[
            str(Path(robot_description_dir).parent.resolve())
            ]
        )

    # gazebo_plugin_path = SetEnvironmentVariable(
    #     name="GZ_SIM_SYSTEM_PLUGIN_PATH",
    #     value="/opt/ros/jazzy/lib"
    # )

    gazebo = IncludeLaunchDescription(
                PythonLaunchDescriptionSource([os.path.join(
                    get_package_share_directory("ros_gz_sim"), "launch"), "/gz_sim.launch.py"]),
                launch_arguments=[
                    ("gz_args", [" -v 4", " -r", " empty.sdf"]
                    )
                ]
             )
    gz_ros2_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        ]
    )

    robots = [
            {"name": "robo1", "x": "0.0", "y": "0.0"},
            {"name": "robo2", "x": "0.0", "y": "-0.5"},
            {"name": "robo3", "x": "0.0", "y": "-1.0"},
            {"name": "robo4", "x": "0.0", "y": "-1.5"}
        ]

    spawn_nodes = []

    for robot in robots:

        robot_description = ParameterValue(Command([
                    "xacro ",
                    LaunchConfiguration("model"),
                    " namespace:=", robot["name"]
                ]),
                value_type=str
            )
        
        rsp_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=robot["name"], 
            parameters=[{
                "robot_description": robot_description,
                "use_sim_time": True,
                "frame_prefix": f"{robot['name']}/" 
            }],
            remappings=[
                (f"/{robot['name']}/clock", "/clock")
            ]
        )

        spawn_node = Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-topic", f"/{robot['name']}/robot_description", 
                "-name", robot["name"],  
                "-x", robot["x"],
                "-y", robot["y"],
                "-z", "0.05"  
            ]
        )

        jsb_spawner = Node(
            package="controller_manager",
            executable="spawner",
            namespace=robot["name"], 
            arguments=[
                "joint_state_broadcaster",
                "--controller-manager", f"/{robot['name']}/controller_manager"
            ]
        )

        diff_drive_spawner = Node(
            package="controller_manager",
            executable="spawner",
            namespace=robot["name"], 
            arguments=[
                "diff_drive_controller",
                "--controller-manager", f"/{robot['name']}/controller_manager"
            ]
        )
        
        # robot_id_num = int(robot["name"].replace("robo", ""))

        # swarm_agent_node = Node(
        #     package="swarm_controller",  
        #     executable="swarm_agent.py",
        #     namespace=robot["name"], 
        #     name="swarm_agent",
        #     parameters=[{
        #         "robot_id": robot_id_num,
        #         "use_sim_time": True,
        #         "spawn_x": float(robot["x"]), 
        #         "spawn_y": float(robot["y"])  
        #     }],
        #     remappings=[
        #         ("cmd_vel", "diff_drive_controller/cmd_vel"), 
        #         ("odom", "diff_drive_controller/odom")
        #     ],
        #     output="screen"
        # )
        
        spawn_nodes.extend([rsp_node, spawn_node, jsb_spawner, diff_drive_spawner ]) #swarm_agent_node

    return LaunchDescription([
        model_arg,
        gazebo_resource_path,
        gazebo,
        gz_ros2_bridge,
    ] + spawn_nodes)