from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'autoland_simulation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')+ glob('config/*.json')+ glob('config/*.rviz')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yao',
    maintainer_email='yaodeng224@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'simulation_launcher = autoland_simulation.simulation_launcher:main',
            'cleanup_px4 = autoland_simulation.cleanup_px4:cleanup_px4',
            'scenario_creator = autoland_simulation.scenario_creator:main',
            'odom_publisher = autoland_simulation.odom_publisher:main',
            'image_publisher = autoland_simulation.image_publisher:main',
        ],
    },
)
