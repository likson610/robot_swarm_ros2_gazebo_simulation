# Wypisuje wiadomość zamiast ją wysyłać
class Publisher:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        print(f"[rclpy-stub] {self.topic} <- {msg}")


class Node:
    def __init__(self, node_name):
        self.node_name = node_name

    def create_publisher(self, msg_type, topic, qos_profile):
        return Publisher(topic)

    def destroy_node(self):
        pass
