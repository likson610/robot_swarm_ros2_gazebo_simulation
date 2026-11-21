from setuptools import find_packages, setup

package_name = 'swarm_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='parallels',
    maintainer_email='parallels@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'swarm_agent.py = swarm_controller.swarm_agent:main',
            'swarm_agent_with_min_oscylacje.py = swarm_controller.swarm_agent_with_min_oscylacje:main',
            'swarm_agent_with_min_problimit.py = swarm_controller.swarm_agent_with_min_problimit:main',
        ],
    },
)
