from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'landing_site_identification'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')+ glob('config/*.json') + glob('config/*.pt') + glob('config/*.safetensors') + glob('config/*.onnx')),
        (os.path.join('share', package_name, 'config', 'fine_tuned_model'), glob('config/fine_tuned_model/*.json') + glob('config/fine_tuned_model/*.safetensors')),
        (os.path.join('share', package_name, 'srv'), glob('srv/*.srv')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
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
            'markerless_landing_node = landing_site_identification.markerless_landing_node:main',
            'segment_everything_node = landing_site_identification.segment_everything_node:main',
            'image_pub = landing_site_identification.image_pub:main',
        ],
    },
)
