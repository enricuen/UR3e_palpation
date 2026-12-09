import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('palpado_ur'), 'config', 'palpado.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('simular_contacto', default_value='false',
                              description='true solo con use_mock_hardware'),
        DeclareLaunchArgument('paso', default_value='0.02'),
        Node(
            package='palpado_ur',
            executable='palpador',
            name='palpador',
            output='screen',
            emulate_tty=True,
            parameters=[config, {
                'simular_contacto': LaunchConfiguration('simular_contacto'),
                'paso': LaunchConfiguration('paso'),
            }],
        ),
    ])
