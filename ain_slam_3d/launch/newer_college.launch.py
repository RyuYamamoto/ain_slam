from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("ain_slam_3d")
    return LaunchDescription([
        DeclareLaunchArgument("bag", description="Path to the Newer College ROS 2 bag"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("loop_closure_enabled", default_value="true"),
        GroupAction([
            SetParameter(name="qos_overrides./os1_cloud_node/points.subscription.reliability",
                         value="reliable"),
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(
                    PathJoinSubstitution([share, "launch", "ain_slam_3d.launch.xml"])
                ),
                launch_arguments={
                    "points_topic": "/os1_cloud_node/points",
                    "imu_topic": "/os1_cloud_node/imu",
                    "use_sim_time": "true",
                    "loop_closure_enabled": LaunchConfiguration("loop_closure_enabled"),
                }.items(),
            ),
        ]),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=[
                "--x", "-0.006253", "--y", "0.011775", "--z", "-0.007645",
                "--frame-id", "base_link", "--child-frame-id", "os1_sensor",
            ],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", PathJoinSubstitution([share, "rviz", "ain_slam_3d.rviz"])],
            parameters=[{"use_sim_time": True}],
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
        ExecuteProcess(
            cmd=["ros2", "bag", "play", LaunchConfiguration("bag"), "--clock", "--delay", "4",
                 "--qos-profile-overrides-path",
                 PathJoinSubstitution([share, "config", "newer_college_playback_qos.yaml"])],
            output="screen",
        ),
    ])
