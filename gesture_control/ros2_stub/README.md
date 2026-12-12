# ros2-stub-local

Zastępcze pakiety `rclpy`, `std_msgs`, `geometry_msgs` — tylko do uruchamiania
`gesture_control.py` na Windowsie bez ROS 2. Publikacje są wypisywane w konsoli,
nic nie jest wysyłane w sieć.

Instalacja do venv projektu:

    .venv\Scripts\python.exe -m pip install .\ros2_stub

Usunięcie:

    .venv\Scripts\python.exe -m pip uninstall ros2-stub-local

Na docelowej platformie (ROS 2) NIE instalować — tam działa prawdziwe rclpy.
