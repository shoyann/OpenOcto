"""Multi-robot embodiment registry for OpenOcto."""
from .registry import RobotSpec, get_robot, list_robots, register_robot

__all__ = ["RobotSpec", "get_robot", "list_robots", "register_robot"]
