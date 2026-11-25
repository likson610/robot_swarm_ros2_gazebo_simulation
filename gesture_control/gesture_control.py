#!/usr/bin/env python3
import argparse
import csv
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


LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


class SystemVerifier:
    """Mierzy czas reakcji od pokazania gestu do publikacji w ROS 2 oraz weryfikuje skutecznosc."""

    BENCHMARK_TASKS = [
        ("KOLUMNA", "Menu 1 (Formacje) -> 1"),
        ("PARY", "Menu 1 (Formacje) -> 2"),
        ("ROZPROSZENIE", "Menu 1 (Formacje) -> 4"),
        ("STOP", "Menu 2 (Ruch) -> 2"),
        ("KOLUMNA", "Menu 1 (Formacje) -> 1"),
        ("PARY", "Menu 1 (Formacje) -> 2"),
        ("ROZPROSZENIE", "Menu 1 (Formacje) -> 4"),
        ("STOP", "Menu 2 (Ruch) -> 2"),
    ]

    def __init__(self, log_file="verification_log.csv", task_timeout_s=12.0):
        self.log_file = log_file
        self.task_timeout_s = task_timeout_s

        # Znaczniki czasowe (zegar monotoniczny)
        self.frame_start_t = None
        self.seq_start_t = None
        self.confirm_start_t = None

        # Metryki pasywne stabilnosci biezacej proby
        self.jitter_drops = 0
        self.buffer_corrections = 0
        self.last_metrics_text = "Oczekiwanie na transmisje ROS 2..."

        # Stan trybu testowego (weryfikacja skutecznosci Ground Truth)
        self.bench_active = False
        self.bench_index = 0
        self.task_start_t = None
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.reaction_times_confirm = []
        self.reaction_times_proc = []
        self.reaction_times_seq = []

        with open(self.log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "topic",
                "payload",
                "expected",
                "verdict",
                "t_proc_ms",
                "t_confirm_ms",
                "t_seq_ms",
                "jitter_drops",
                "buffer_corrections",
            ])

    def on_frame_start(self):
        self.frame_start_t = time.perf_counter()

    def on_finger_change(
        self,
        prev_fingers,
        new_fingers,
        menu_level,
        buffered_input,
        frames_held,
        hold_threshold,
        armed=False,
    ):
        now = time.perf_counter()

        # Wykrywanie niestabilnosci (zerwanie przytrzymania przed przekroczeniem progu)
        if 0 < frames_held <= hold_threshold and prev_fingers != -1:
            if prev_fingers in [1, 2, 3, 4, 5] or (
                prev_fingers == 0 and (buffered_input is not None or armed)
            ):
                self.jitter_drops += 1

        # Start pomiaru pelnej sekwencji w podmenu wysylajacych komendy (poziomy 1, 2, 41, 42)
        if menu_level in [1, 2, 41, 42] and new_fingers in [1, 2, 3, 4]:
            if self.seq_start_t is None:
                self.seq_start_t = now

        # Start pomiaru czasu reakcji na gest zatwierdzajacy (piesc = 0 palcow)
        if new_fingers == 0 and (
            buffered_input is not None or (menu_level == 42 and armed)
        ):
            self.confirm_start_t = now

    def on_buffer_set(self, old_buf, new_buf):
        if old_buf is not None and old_buf != new_buf:
            self.buffer_corrections += 1

    def reset_attempt_timers(self):
        self.seq_start_t = None
        self.confirm_start_t = None
        self.jitter_drops = 0
        self.buffer_corrections = 0

    def start_benchmark(self):
        self.bench_active = True
        self.bench_index = 0
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.reaction_times_confirm.clear()
        self.reaction_times_proc.clear()
        self.reaction_times_seq.clear()
        self.reset_attempt_timers()
        self.task_start_t = time.perf_counter()
        expected, hint = self.BENCHMARK_TASKS[0]
        print(f"\n=== START TESTU SKUTECZNOSCI ({len(self.BENCHMARK_TASKS)} prob) ===")
        print(f"[ZADANIE 1/{len(self.BENCHMARK_TASKS)}] Wyslij: {expected} ({hint})")

    def stop_benchmark(self):
        if not self.bench_active:
            return
        self.bench_active = False
        self._print_summary(aborted=True)

    def check_timeout(self):
        if not self.bench_active:
            return
        if (time.perf_counter() - self.task_start_t) > self.task_timeout_s:
            expected, _ = self.BENCHMARK_TASKS[self.bench_index]
            self.fn += 1
            self._log_row("-", "TIMEOUT", expected, "FN_TIMEOUT", 0.0, 0.0, 0.0)
            print(f"[WERYFIKACJA] FN_TIMEOUT (oczekiwano: {expected})")
            self.last_metrics_text = f"TIMEOUT! Oczekiwano: {expected} (FN)"
            self._next_task()

    def on_ros_publish(self, topic, payload):
        now = time.perf_counter()
        t_proc_ms = (now - self.frame_start_t) * 1000.0 if self.frame_start_t else 0.0
        t_confirm_ms = (now - self.confirm_start_t) * 1000.0 if self.confirm_start_t else 0.0
        t_seq_ms = (now - self.seq_start_t) * 1000.0 if self.seq_start_t else 0.0

        expected = "-"
        verdict = "NORMAL"

        if self.bench_active and topic == "/swarm_command":
            expected, _ = self.BENCHMARK_TASKS[self.bench_index]
            if payload == expected:
                verdict = "TP"
                self.tp += 1
                self.reaction_times_confirm.append(t_confirm_ms)
                self.reaction_times_proc.append(t_proc_ms)
                if t_seq_ms > 0:
                    self.reaction_times_seq.append(t_seq_ms)
            else:
                verdict = "FP_WRONG"
                self.fp += 1

            self._log_row(topic, payload, expected, verdict, t_proc_ms, t_confirm_ms, t_seq_ms)
            print(
                f"[POMIAR] {topic}={payload} (oczekiwano: {expected}) | "
                f"T_confirm={t_confirm_ms:.1f}ms | T_seq={t_seq_ms:.1f}ms | "
                f"T_proc={t_proc_ms:.1f}ms | Jitter={self.jitter_drops} | Wynik={verdict}"
            )
            self.last_metrics_text = (
                f"Przesyl: {t_confirm_ms:.0f}ms (proc: {t_proc_ms:.1f}ms) | "
                f"Jitter: {self.jitter_drops} | {verdict}"
            )
            self._next_task()
        else:
            self._log_row(topic, payload, expected, verdict, t_proc_ms, t_confirm_ms, t_seq_ms)
            print(
                f"[POMIAR] {topic}={payload} | T_confirm={t_confirm_ms:.1f}ms | "
                f"T_seq={t_seq_ms:.1f}ms | T_proc={t_proc_ms:.1f}ms | "
                f"Jitter={self.jitter_drops} | Wynik={verdict}"
            )
            self.last_metrics_text = (
                f"Przesyl: {t_confirm_ms:.0f}ms (proc: {t_proc_ms:.1f}ms) | "
                f"Jitter: {self.jitter_drops} | {verdict}"
            )

    def _next_task(self):
        self.bench_index += 1
        if self.bench_index >= len(self.BENCHMARK_TASKS):
            self.bench_active = False
            self._print_summary(aborted=False)
        else:
            self.task_start_t = time.perf_counter()
            expected, hint = self.BENCHMARK_TASKS[self.bench_index]
            print(
                f"[ZADANIE {self.bench_index + 1}/{len(self.BENCHMARK_TASKS)}] "
                f"Wyslij: {expected} ({hint})"
            )

    def _print_summary(self, aborted=False):
        total = self.tp + self.fp + self.fn
        acc = (self.tp / total * 100.0) if total else 0.0
        avg_c = (
            sum(self.reaction_times_confirm) / len(self.reaction_times_confirm)
            if self.reaction_times_confirm
            else 0.0
        )
        avg_p = (
            sum(self.reaction_times_proc) / len(self.reaction_times_proc)
            if self.reaction_times_proc
            else 0.0
        )
        avg_s = (
            sum(self.reaction_times_seq) / len(self.reaction_times_seq)
            if self.reaction_times_seq
            else 0.0
        )
        header = "PRZERWANO TEST" if aborted else "KONIEC TESTU"
        print(
            f"\n=== {header} ===\n"
            f"Skutecznosc: {acc:.1f}% (TP={self.tp}, FP={self.fp}, FN={self.fn})\n"
            f"Sredni czas zatwierdzenie->przesyl (T_confirm): {avg_c:.1f} ms\n"
            f"Sredni czas pelnej sekwencji (T_seq):          {avg_s:.1f} ms\n"
            f"Sredni czas przetwarzania klatki (T_proc):     {avg_p:.1f} ms\n"
            f"Raport zapisany w: {self.log_file}\n"
        )
        self.last_metrics_text = (
            f"{header}: Skutecznosc {acc:.1f}% | Sr. T_confirm: {avg_c:.0f}ms"
        )

    def _log_row(self, topic, payload, expected, verdict, t_proc, t_confirm, t_seq):
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                f"{time.time():.3f}",
                topic,
                payload,
                expected,
                verdict,
                f"{t_proc:.2f}",
                f"{t_confirm:.2f}",
                f"{t_seq:.2f}",
                self.jitter_drops,
                self.buffer_corrections,
            ])

    def get_benchmark_banner(self):
        if not self.bench_active:
            return "Klawisze: [t] start testu | [s] przerwij test | [q] wyjscie"
        expected, hint = self.BENCHMARK_TASKS[self.bench_index]
        left = max(0.0, self.task_timeout_s - (time.perf_counter() - self.task_start_t))
        return (
            f"TEST [{self.bench_index + 1}/{len(self.BENCHMARK_TASKS)}]: "
            f"Wyslij {expected} ({hint}) | {left:.1f}s"
        )


class SwarmPublisher(Node):
    def __init__(self, verifier=None):
        super().__init__("gesture_control")
        self.verifier = verifier
        self.command_pub = self.create_publisher(String, "/swarm_command", LATCHED_QOS)
        self.target_pub = self.create_publisher(Point, "/swarm_target", LATCHED_QOS)
        self.param_pub = self.create_publisher(String, "/swarm_param", LATCHED_QOS)

    def send_command(self, command):
        msg = String()
        msg.data = command
        self.command_pub.publish(msg)
        if self.verifier:
            self.verifier.on_ros_publish("/swarm_command", command)

    def send_target(self, x, y):
        msg = Point()
        msg.x = float(x)
        msg.y = float(y)
        msg.z = 0.0
        self.target_pub.publish(msg)
        if self.verifier:
            self.verifier.on_ros_publish("/swarm_target", f"({x},{y})")

    def send_param(self, name, percent):
        msg = String()
        msg.data = f"{name}:{percent}"
        self.param_pub.publish(msg)
        if self.verifier:
            self.verifier.on_ros_publish("/swarm_param", msg.data)


class SwarmActions:
    def __init__(self, publisher):
        self.publisher = publisher
        self.last_formation = "KOLUMNA"
        self.last_command = "-"
        self.target = (0.0, 0.0)
        self.home = (0.0, 0.0)
        self.params = {"dystans": None, "predkosc": None}

    def formation(self, name, label):
        self.last_formation = name
        self.last_command = name
        self.publisher.send_command(name)
        print(f">>> Wykonano: {label} -> /swarm_command: {name}")

    def start(self):
        self.last_command = self.last_formation
        self.publisher.send_command(self.last_formation)
        print(f">>> Wykonano: Start -> /swarm_command: {self.last_formation}")

    def stop(self):
        self.last_command = "STOP"
        self.publisher.send_command("STOP")
        print(">>> Wykonano: Stop -> /swarm_command: STOP")

    def go_home(self):
        self.target = self.home
        self.publisher.send_target(*self.home)
        self.last_command = self.last_formation
        self.publisher.send_command(self.last_formation)
        print(f">>> Wykonano: Baza -> cel ({self.home[0]:.1f}, {self.home[1]:.1f}), {self.last_formation}")

    def set_home(self):
        self.home = self.target
        print(f">>> Set home: ({self.home[0]:.1f}, {self.home[1]:.1f})")

    def set_target(self, x, y):
        self.target = (float(x), float(y))
        self.publisher.send_target(x, y)
        print(f">>> Cel ustawiony i wyslany: ({x}, {y})")

    def unavailable(self, label):
        print(f">>> {label}: brak obslugi w agencie roju, nic nie wyslano")
        
    def set_param(self, name, percent):
        self.params[name] = percent
        self.publisher.send_param(name, percent)
        print(f">>> Zapisano i wyslano parametr {name}: {percent}%")


class HandDetector:
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17), (5, 17),
    ]
    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_KNUCKLES = [6, 10, 14, 18]

    def __init__(self, model_path="hand_landmarker.task"):
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        # Tryb VIDEO wlacza sledzenie dloni miedzy klatkami: detektor dloni (BlazePalm)
        # uruchamiany jest tylko dla pierwszej klatki lub po utracie dloni, a w pozostalych
        # klatkach obszar dloni wyznaczany jest z punktow z poprzedniej klatki.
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

    def _next_timestamp_ms(self):
        # W trybie VIDEO znaczniki czasu musza byc scisle rosnace.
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

            if abs(points[4][0] - points[17][0]) > abs(points[3][0] - points[17][0]):
                fingers_state[0] = True

            for i, (tip, knuckle) in enumerate(zip(self.FINGER_TIPS, self.FINGER_KNUCKLES)):
                if points[tip][1] < points[knuckle][1]:
                    fingers_state[i + 1] = True

            data["total"] = sum(fingers_state)

            ref_dist = math.hypot(points[17][0] - points[5][0], points[17][1] - points[5][1])
            if ref_dist > 0:
                dist = math.hypot(points[8][0] - points[4][0], points[8][1] - points[4][1])
                raw_slider = (dist / ref_dist) / 2.5
                data["slider"] = min(max(raw_slider, 0.0), 1.0)

        return data


class GestureMenu:
    MENU_NAMES = {
        0: "Menu Glowne",
        1: "Menu Formacji",
        2: "Menu Ruchu",
        3: "Parametry",
        4: "Cel",
        31: "Ustawianie: Dystans",
        32: "Ustawianie: Predkosc",
        41: "Cel: os X (Krokowo: 1=+1, 2=+10, 3=-1, 4=-10)",
        42: "Cel: os Y (Krokowo: 1=+1, 2=+10, 3=-1, 4=-10)",
    }

    def __init__(self, actions, verifier=None, hold_threshold=15):
        self.actions = actions
        self.verifier = verifier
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

        if self.current_menu_level in [41, 42]:
            if total_fingers == self.last_input:
                self.frames_held += 1
            else:
                if self.verifier:
                    self.verifier.on_finger_change(
                        self.last_input,
                        total_fingers,
                        self.current_menu_level,
                        self.buffered_input,
                        self.frames_held,
                        self.hold_threshold,
                        armed=self.armed,
                    )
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
                elif self.current_menu_level == 42:
                    self.actions.set_target(self.target_x, self.active_coord_val)
                    self.current_menu_level = 0
                    self.armed = False
                    if self.verifier:
                        self.verifier.reset_attempt_timers()
                self.frames_held = 0
            return

        if total_fingers == self.last_input:
            self.frames_held += 1
        else:
            if self.verifier:
                self.verifier.on_finger_change(
                    self.last_input,
                    total_fingers,
                    self.current_menu_level,
                    self.buffered_input,
                    self.frames_held,
                    self.hold_threshold,
                )
            self.frames_held = 0
            self.last_input = total_fingers

        if self.frames_held > self.hold_threshold:
            if total_fingers in [1, 2, 3, 4, 5]:
                if self.buffered_input != total_fingers:
                    if self.verifier:
                        self.verifier.on_buffer_set(self.buffered_input, total_fingers)
                    self.buffered_input = total_fingers
                    print(f"[BUFFER] Gotowe: {self.buffered_input}")

            elif total_fingers == 0 and self.buffered_input is not None:
                self._execute_menu_routing()

    def _execute_menu_routing(self):
        cmd = self.buffered_input
        lvl = self.current_menu_level

        if cmd == 5:
            self.current_menu_level = 0
            print(">>> Powrot do Menu Glownego")
            self._reset_buffer()
            return

        if lvl == 0:
            if cmd == 1:
                self.current_menu_level = 1
            elif cmd == 2:
                self.current_menu_level = 2
            elif cmd == 3:
                self.current_menu_level = 3
            elif cmd == 4:
                self.current_menu_level = 4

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
            if cmd == 1:
                self.current_menu_level = 31
                self.active_slider_val = 0.0
                self.armed = False
            elif cmd == 2:
                self.current_menu_level = 32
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
        if self.verifier:
            self.verifier.reset_attempt_timers()

    def get_status_info(self):
        menu_name = self.MENU_NAMES.get(self.current_menu_level, "Nieznany")

        if self.current_menu_level in [31, 32]:
            buf_text = f"Suwak: {int(self.active_slider_val * 100)}% (Zacisnij by zapisac)"
        elif self.current_menu_level in [41, 42]:
            buf_text = f"Biezaca wartosc: {self.active_coord_val} (Zacisnij by zapisac)"
        else:
            buf_text = str(self.buffered_input) if self.buffered_input is not None else "Brak"

        return menu_name, buf_text


class GestureApp:
    def __init__(self, model_path, camera_index, log_file, task_timeout, hold_threshold):
        self.verifier = SystemVerifier(log_file=log_file, task_timeout_s=task_timeout)
        self.publisher = SwarmPublisher(verifier=self.verifier)
        self.actions = SwarmActions(self.publisher)
        self.cap = cv2.VideoCapture(camera_index)
        self.detector = HandDetector(model_path)
        self.menu = GestureMenu(self.actions, verifier=self.verifier, hold_threshold=hold_threshold)

    def run(self):
        if not self.cap.isOpened():
            print("Nie mozna otworzyc zrodla wideo. Sprawdz --camera (numer, plik lub adres) oraz /dev/video*")
            self.cleanup()
            return

        print("System started")
        print(">>> Menu Glowne")
        print("Klawisze w oknie podgladu: [t] start testu skutecznosci, [s] zatrzymaj test, [q] wyjscie")

        while True:
            success, img = self.cap.read()
            if not success:
                break

            self.verifier.on_frame_start()
            self.verifier.check_timeout()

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

            cv2.putText(img, self.verifier.last_metrics_text, (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

            banner_color = (0, 255, 255) if self.verifier.bench_active else (220, 220, 220)
            cv2.putText(img, self.verifier.get_benchmark_banner(), (10, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, banner_color, 2)

            tx, ty = self.actions.target
            cv2.putText(img, f'Cel: ({tx:.1f}, {ty:.1f})  Komenda: {self.actions.last_command}',
                        (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Sterowanie Gestami", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("t"):
                self.menu.current_menu_level = 0
                self.menu._reset_buffer()
                self.verifier.start_benchmark()
            elif key == ord("s"):
                self.verifier.stop_benchmark()

        self.cleanup()

    def cleanup(self):
        if self.verifier.bench_active:
            self.verifier.stop_benchmark()
        self.cap.release()
        cv2.destroyAllWindows()
        self.publisher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Sterowanie rojem za pomoca gestow z weryfikacja czasu reakcji.")
    parser.add_argument("--model", default="hand_landmarker.task", help="Sciezka do modelu MediaPipe")
    parser.add_argument("--camera", default="0", help="Indeks kamery, plik wideo lub URL")
    parser.add_argument("--log", default="verification_log.csv", help="Plik wyjsciowy CSV z pomiarami")
    parser.add_argument("--timeout", type=float, default=12.0, help="Limit czasu na zadanie w tescie [s]")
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
        log_file=args.log,
        task_timeout=args.timeout,
        hold_threshold=args.hold,
    )
    try:
        app.run()
    except KeyboardInterrupt:
        app.cleanup()


if __name__ == "__main__":
    main()
