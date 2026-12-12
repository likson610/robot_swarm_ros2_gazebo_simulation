from enum import IntEnum


class ReliabilityPolicy(IntEnum):
    RELIABLE = 1


class DurabilityPolicy(IntEnum):
    TRANSIENT_LOCAL = 1


# Ustawienia są przyjmowane, ale bez ROS 2 nic nie zmieniają
class QoSProfile:
    def __init__(self, depth, reliability, durability):
        self.depth = depth
        self.reliability = reliability
        self.durability = durability
