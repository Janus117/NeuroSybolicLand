from setuptools import setup
import os
from glob import glob

package_name = 'autoland_core'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yao',
    maintainer_email='yaodeng224@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'precision_landing_node = autoland_core.precesion_landing_node:main',
            'drone_controller_cli = autoland_core.drone_controller_cli:main',
            'cli = autoland_core.cli:main',
            'bagger_node = autoland_core.bagger:main',
            'merge_bags = autoland_core.merge_bags:main',
            'mcap_recover = autoland_core.mcap_recover:main',
            'offboard_control_node = autoland_core.offboard_control_node:main',
            'system_testing_script = autoland_core.system_testing_script:main',
            'hitl_test = autoland_core.hitl_testing_script:main',
            'node_performance_calculator = autoland_core.node_performance_calculator:main',
        ],
    },
)
