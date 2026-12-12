"""Zastępcze rclpy do testów bez ROS 2: wiadomości trafiają tylko do konsoli."""
import sys

_initialized = False


def init():
    global _initialized
    _initialized = True
    print("[rclpy-stub] init - tryb testowy bez ROS 2, nic nie jest wysylane", file=sys.stderr)


def ok():
    return _initialized


def shutdown():
    global _initialized
    _initialized = False
