#!/usr/bin/env python3
"""Sterowanie rojem robotów za pomocą gestów dłoni (MediaPipe + ROS 2)."""
import argparse
import math
import os
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from geometry_msgs.msg import Point
from std_msgs.msg import String


# Ostatnia wiadomość jest zapamiętywana dla węzłów, które dołączą później
LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


# Wysyła komendy, cel i parametry do roju przez ROS 2
class SwarmPublisher(Node):
    def __init__(self):
        super().__init__("gesture_control")
        self.command_pub = self.create_publisher(String, "/swarm_command", LATCHED_QOS)
        self.target_pub = self.create_publisher(Point, "/swarm_target", LATCHED_QOS)
        self.param_pub = self.create_publisher(String, "/swarm_param", LATCHED_QOS)

    def send_command(self, command):
        msg = String()
        msg.data = command
        self.command_pub.publish(msg)

    def send_target(self, x, y):
        msg = Point()
        msg.x = float(x)
        msg.y = float(y)
        msg.z = 0.0
        self.target_pub.publish(msg)

    def send_param(self, name, percent):
        msg = String()
        msg.data = f"{name}:{percent}"
        self.param_pub.publish(msg)


# Zamienia wybory z menu na rozkazy dla roju
class SwarmActions:
    def __init__(self, publisher):
        self.publisher = publisher
        self.last_formation = "KOLUMNA"
        self.last_command = "-"
        self.target = (0.0, 0.0)
        self.home = (0.0, 0.0)

    def formation(self, name, label):
        self.last_formation = name
        self.last_command = name
        self.publisher.send_command(name)
        print(f"Wykonano: {label} -> /swarm_command: {name}")

    def start(self):
        self.last_command = self.last_formation
        self.publisher.send_command(self.last_formation)
        print(f"Wykonano: Start -> /swarm_command: {self.last_formation}")

    def stop(self):
        self.last_command = "STOP"
        self.publisher.send_command("STOP")
        print("Wykonano: Stop -> /swarm_command: STOP")

    def go_home(self):
        self.target = self.home
        self.publisher.send_target(*self.home)
        self.last_command = self.last_formation
        self.publisher.send_command(self.last_formation)
        print(f"Wykonano: Baza -> cel ({self.home[0]:.1f}, {self.home[1]:.1f}), {self.last_formation}")

    def set_home(self):
        self.home = self.target
        print(f"Set home: ({self.home[0]:.1f}, {self.home[1]:.1f})")

    def set_target(self, x, y):
        self.target = (float(x), float(y))
        self.publisher.send_target(x, y)
        print(f"Cel ustawiony i wyslany: ({x}, {y})")

    def set_param(self, name, percent):
        self.publisher.send_param(name, percent)
        print(f"Zapisano i wyslano parametr {name}: {percent}%")


# Wykrywa dłoń, liczy wyprostowane palce i wartość suwaka
class HandDetector:
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17), (5, 17),
    ]
    # Punkty dłoni MediaPipe: opuszki i stawy czterech palców (bez kciuka)
    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_KNUCKLES = [6, 10, 14, 18]

    def __init__(self, model_path="hand_landmarker.task"):
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    # Tryb VIDEO wymaga stale rosnących znaczników czasu
    def _next_timestamp_ms(self):
        now_ms = int(time.monotonic() * 1000)
        self._last_timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        return self._last_timestamp_ms

    def process_and_count(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        detection_result = self.detector.detect_for_video(mp_image, self._next_timestamp_ms())

        data = {"total": 0, "slider": 0.0}

        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            points = []
            for landmark in hand_landmarks:
                x = int(landmark.x * img.shape[1])
                y = int(landmark.y * img.shape[0])
                points.append((x, y))

            for p1, p2 in self.HAND_CONNECTIONS:
                cv2.line(img, points[p1], points[p2], (0, 255, 0), 2)
            for x, y in points:
                cv2.circle(img, (x, y), 5, (0, 0, 255), cv2.FILLED)

            fingers_state = [False, False, False, False, False]

            # Kciuk jest sprawdzany w osi X, pozostałe palce w osi Y
            if abs(points[4][0] - points[17][0]) > abs(points[3][0] - points[17][0]):
                fingers_state[0] = True

            for i, (tip, knuckle) in enumerate(zip(self.FINGER_TIPS, self.FINGER_KNUCKLES)):
                if points[tip][1] < points[knuckle][1]:
                    fingers_state[i + 1] = True

            data["total"] = sum(fingers_state)

            # Suwak: odległość kciuk-wskazujący względem szerokości dłoni
            ref_dist = math.hypot(points[17][0] - points[5][0], points[17][1] - points[5][1])
            if ref_dist > 0:
                dist = math.hypot(points[8][0] - points[4][0], points[8][1] - points[4][1])
                raw_slider = (dist / ref_dist) / 2.5
                data["slider"] = min(max(raw_slider, 0.0), 1.0)

        return data


# Maszyna stanów: palce wybierają opcję, zaciśnięta pięść zatwierdza
class GestureMenu:
    MENU_NAMES = {
        0: "Menu Glowne",
        1: "Menu Formacji",
        2: "Menu Ruchu",
        3: "Parametry",
        4: "Cel",
        31: "Ustawianie: Dystans",
        32: "Ustawianie: Prędkość",
        41: "Cel: os X (Krokowo: 1=+1, 2=+10, 3=-1, 4=-10)",
        42: "Cel: os Y (Krokowo: 1=+1, 2=+10, 3=-1, 4=-10)",
    }

    def __init__(self, actions, hold_threshold=15):
        self.actions = actions
        self.current_menu_level = 0
        self.buffered_input = None
        self.last_input = -1
        self.frames_held = 0
        self.hold_threshold = hold_threshold
        self.armed = False

        self.active_slider_val = 0.0
        self.active_coord_val = 0
        self.target_x = 0

    def update(self, data):
        total_fingers = data["total"]
        slider_val = data["slider"]

        # Ustawianie dystansu lub prędkości suwakiem
        if self.current_menu_level in [31, 32]:
            if total_fingers >= 2:
                self.active_slider_val = slider_val
                self.armed = True
                self.frames_held = 0
            elif total_fingers == 0 and self.armed:
                self.frames_held += 1
                if self.frames_held > self.hold_threshold:
                    name = "dystans" if self.current_menu_level == 31 else "predkosc"
                    self.actions.set_param(name, int(self.active_slider_val * 100))
                    self.current_menu_level = 0
                    self.frames_held = 0
                    self.armed = False
            else:
                self.frames_held = 0
            return

        # Krokowe ustawianie współrzędnych celu
        if self.current_menu_level in [41, 42]:
            if total_fingers == self.last_input:
                self.frames_held += 1
            else:
                self.frames_held = 0
                self.last_input = total_fingers

            if total_fingers != 0:
                self.armed = True

            if self.frames_held > 0 and self.frames_held % self.hold_threshold == 0:
                if total_fingers == 1:
                    self.active_coord_val += 1
                elif total_fingers == 2:
                    self.active_coord_val += 10
                elif total_fingers == 3:
                    self.active_coord_val -= 1
                elif total_fingers == 4:
                    self.active_coord_val -= 10
                elif total_fingers == 5:
                    self.active_coord_val = 0

            if total_fingers == 0 and self.armed and self.frames_held == self.hold_threshold:
                if self.current_menu_level == 41:
                    self.target_x = self.active_coord_val
                    print(f">>> Zapisano X = {self.target_x}")
                    self.current_menu_level = 42
                    self.active_coord_val = 0
                    self.armed = False
                else:
                    self.actions.set_target(self.target_x, self.active_coord_val)
                    self.current_menu_level = 0
                    self.armed = False
                self.frames_held = 0
            return

        # Zwykłe menu: gest musi być utrzymany dłużej niż hold_threshold klatek
        if total_fingers == self.last_input:
            self.frames_held += 1
        else:
            self.frames_held = 0
            self.last_input = total_fingers

        if self.frames_held > self.hold_threshold:
            if total_fingers in [1, 2, 3, 4, 5]:
                if self.buffered_input != total_fingers:
                    self.buffered_input = total_fingers
                    print(f"[BUFFER] Gotowe: {self.buffered_input}")

            elif total_fingers == 0 and self.buffered_input is not None:
                self._execute_menu_routing()

    # Wykonuje zatwierdzoną opcję; 5 palców wraca do menu głównego
    def _execute_menu_routing(self):
        cmd = self.buffered_input
        lvl = self.current_menu_level

        if cmd == 5:
            self.current_menu_level = 0
            print("Powrot do Menu Glownego")
            self._reset_buffer()
            return

        if lvl == 0:
            self.current_menu_level = cmd

        elif lvl == 1:
            if cmd == 1:
                self.actions.formation("KOLUMNA", "Kolumna")
            elif cmd == 2:
                self.actions.formation("PARY", "Pary")
            elif cmd == 3:
                self.actions.formation("KOLO", "Kolo")
            elif cmd == 4:
                self.actions.formation("ROZPROSZENIE", "Rozproszenie")
            self.current_menu_level = 0

        elif lvl == 2:
            if cmd == 1:
                self.actions.start()
            elif cmd == 2:
                self.actions.stop()
            elif cmd == 3:
                self.actions.formation("SCALANIE", "Scalanie")
            elif cmd == 4:
                self.actions.go_home()
            self.current_menu_level = 0

        elif lvl == 3:
            if cmd in [1, 2]:
                self.current_menu_level = 31 if cmd == 1 else 32
                self.active_slider_val = 0.0
                self.armed = False

        elif lvl == 4:
            if cmd == 1:
                self.current_menu_level = 41
                self.active_coord_val = 0
                self.armed = False
            elif cmd == 2:
                self.actions.set_home()
                self.current_menu_level = 0

        self._reset_buffer()

    def _reset_buffer(self):
        self.buffered_input = None
        self.frames_held = 0

    def get_status_info(self):
        menu_name = self.MENU_NAMES.get(self.current_menu_level, "Nieznany")

        if self.current_menu_level in [31, 32]:
            buf_text = f"Suwak: {int(self.active_slider_val * 100)}% (Zacisnij by zapisać)"
        elif self.current_menu_level in [41, 42]:
            buf_text = f"Bieżąca wartość: {self.active_coord_val} (Zacisnij by zapisać)"
        else:
            buf_text = str(self.buffered_input) if self.buffered_input is not None else "Brak"

        return menu_name, buf_text


# Główna pętla: kamera, detekcja, menu i podgląd
class GestureApp:
    def __init__(self, model_path, camera_index, hold_threshold):
        self.publisher = SwarmPublisher()
        self.actions = SwarmActions(self.publisher)
        self.cap = cv2.VideoCapture(camera_index)
        self.detector = HandDetector(model_path)
        self.menu = GestureMenu(self.actions, hold_threshold=hold_threshold)

    def run(self):
        if not self.cap.isOpened():
            print("Nie mozna otworzyć źródła wideo. Sprawdź --camera (numer, plik lub adres) oraz /dev/video*")
            self.cleanup()
            return

        print("Menu Główne")
        print("Klawisz [q] zamyka system")

        while True:
            success, img = self.cap.read()
            if not success:
                break

            img = cv2.flip(img, 1)
            data = self.detector.process_and_count(img)
            self.menu.update(data)
            menu_name, buf_text = self.menu.get_status_info()

            cv2.putText(img, f'Palce (Suma): {data["total"]}', (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
            cv2.putText(img, f'Stan: {menu_name}', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 100, 0), 2)

            ui_color = (0, 165, 255)
            if self.menu.current_menu_level in [31, 32, 41, 42]:
                ui_color = (0, 255, 255)

            cv2.putText(img, f'Bufor: {buf_text}', (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, ui_color, 2)

            tx, ty = self.actions.target
            cv2.putText(img, f'Cel: ({tx:.1f}, {ty:.1f})  Komenda: {self.actions.last_command}',
                        (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Sterowanie Gestami", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.publisher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Sterowanie rojem za pomoca gestow.")
    parser.add_argument("--model", default="hand_landmarker.task", help="Sciezka do modelu MediaPipe")
    parser.add_argument("--camera", default="0", help="Indeks kamery, plik wideo lub URL")
    parser.add_argument("--hold", type=int, default=15, help="Liczba klatek przytrzymania gestu")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        print(f"Brak pliku modelu: {args.model}")
        print(f"Pobierz: wget -O hand_landmarker.task {MODEL_URL}")
        sys.exit(1)

    source = int(args.camera) if args.camera.isdigit() else args.camera

    rclpy.init()
    app = GestureApp(
        model_path=args.model,
        camera_index=source,
        hold_threshold=args.hold,
    )
    try:
        app.run()
    except KeyboardInterrupt:
        app.cleanup()


if __name__ == "__main__":
    main()
