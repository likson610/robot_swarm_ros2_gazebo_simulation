#!/usr/bin/env python3
"""Testy sterowania gestami bez ROS 2.

Używa detekcji i menu z gesture_control.py, a raport z długiego testu tworzy test_report.py.
Klawisze: [h] widok, [c] kalibracja odległości, [f] długi test, [s] przerwij test, [q] wyjście.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time
import types

import cv2


# Puste moduły ROS, żeby zaimportować gesture_control bez ROS 2
def _install_ros_stubs():
    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    policy = types.SimpleNamespace(RELIABLE=None, TRANSIENT_LOCAL=None)
    module("rclpy")
    module("rclpy.node", Node=_Dummy)
    module("rclpy.qos", QoSProfile=_Dummy, DurabilityPolicy=policy, ReliabilityPolicy=policy)
    module("geometry_msgs")
    module("geometry_msgs.msg", Point=_Dummy)
    module("std_msgs")
    module("std_msgs.msg", String=_Dummy)


_install_ros_stubs()
from gesture_control import GestureMenu, HandDetector, SwarmActions

FONT = cv2.FONT_HERSHEY_SIMPLEX
FINGER_NAMES = ["Kciuk", "Wskaz.", "Srodk.", "Serd.", "Maly"]
MENU_PL = {0: "Menu Główne", 1: "Menu Formacji", 2: "Menu Ruchu", 3: "Parametry", 4: "Cel"}

# Zadania testu komend: (komenda, sekwencja gestów)
CMD_TASKS = [
    ("KOLUMNA", "1 -> 1"),
    ("PARY", "1 -> 2"),
    ("KOLO", "1 -> 3"),
    ("ROZPROSZENIE", "1 -> 4"),
    ("STOP", "2 -> 2"),
    ("SCALANIE", "2 -> 3"),
]


# Mierzy czasy reakcji i stabilność gestów
class ReactionTimer:
    def __init__(self):
        self.frame_start_t = None
        self.reset_attempt_timers()

    def on_frame_start(self):
        self.frame_start_t = time.perf_counter()

    def on_finger_change(self, prev_fingers, new_fingers, menu_level, buffered_input,
                         frames_held, hold_threshold, armed):
        now = time.perf_counter()

        # Gest przerwany przed upływem wymaganego czasu
        if 0 < frames_held <= hold_threshold and prev_fingers != -1:
            if prev_fingers in [1, 2, 3, 4, 5] or (
                prev_fingers == 0 and (buffered_input is not None or armed)
            ):
                self.jitter_drops += 1

        if menu_level in [1, 2, 41, 42] and new_fingers in [1, 2, 3, 4]:
            if self.seq_start_t is None:
                self.seq_start_t = now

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

    def timing(self):
        now = time.perf_counter()

        def ms(start):
            return (now - start) * 1000.0 if start else 0.0

        return {
            "t_proc_ms": ms(self.frame_start_t),
            "t_confirm_ms": ms(self.confirm_start_t),
            "t_seq_ms": ms(self.seq_start_t),
            "jitter": self.jitter_drops,
            "korekty": self.buffer_corrections,
        }


# Menu z gesture_control rozszerzone o pomiary
class MeasuredMenu(GestureMenu):
    def __init__(self, actions, timer, hold_threshold=15):
        super().__init__(actions, hold_threshold=hold_threshold)
        self.timer = timer

    def update(self, data):
        lvl0, buf0 = self.current_menu_level, self.buffered_input
        last0, held0, armed0 = self.last_input, self.frames_held, self.armed
        super().update(data)
        t = self.timer
        if self.last_input != last0:
            t.on_finger_change(last0, self.last_input, lvl0, buf0, held0, self.hold_threshold,
                               armed=lvl0 in (41, 42) and armed0)
        if buf0 is not None and self.buffered_input is not None and buf0 != self.buffered_input:
            t.on_buffer_set(buf0, self.buffered_input)
        if lvl0 == 42 and self.current_menu_level == 0:
            t.reset_attempt_timers()

    def _reset_buffer(self):
        super()._reset_buffer()
        self.timer.reset_attempt_timers()


# cv2.imwrite nie obsługuje polskich znaków w ścieżce na Windows
def save_jpg(path, img, quality=92):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    try:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    except OSError as e:
        print(f"[UWAGA] Blad zapisu {path}: {e}")
        return False


def finger_word(n):
    return "PALEC" if n == 1 else ("PALCE" if 2 <= n <= 4 else "PALCOW")


# Zastępuje SwarmPublisher: wypisuje komendy zamiast je wysyłać
class FakePublisher:
    def __init__(self, timer):
        self.timer = timer
        self.listener = None

    def send_command(self, command):
        print(f"[BEZ ROS] /swarm_command <- {command}")
        if self.listener:
            self.listener(command, self.timer.timing())

    def send_target(self, x, y):
        print(f"[BEZ ROS] /swarm_target <- ({x}, {y}, 0.0)")

    def send_param(self, name, percent):
        print(f"[BEZ ROS] /swarm_param <- {name}:{percent}")


# Zapamiętuje ostatni wynik MediaPipe
class ResultRecorder:
    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def detect_for_video(self, *a, **k):
        self.last = self.inner.detect_for_video(*a, **k)
        return self.last

    def hand_detected(self):
        return bool(self.last and self.last.hand_landmarks)

    def landmarks(self):
        return self.last.hand_landmarks[0] if self.hand_detected() else None

    def finger_states(self):
        lm = self.landmarks()
        if lm is None:
            return None
        states = [abs(lm[4].x - lm[17].x) > abs(lm[3].x - lm[17].x)]
        for tip, knuckle in zip(HandDetector.FINGER_TIPS, HandDetector.FINGER_KNUCKLES):
            states.append(lm[tip].y < lm[knuckle].y)
        return states


# Odległość dłoni od kamery: D = f_px * szerokość dłoni [cm] / szerokość dłoni [px]
class DistanceEstimator:
    def __init__(self, palm_width_cm=8.0, fov_deg=60.0, calib_dist_cm=50.0):
        self.palm_width_cm = palm_width_cm
        self.fov_deg = fov_deg
        self.calib_dist_cm = calib_dist_cm
        self.f_px = None
        self.calibrated = False
        self.smoothed = None

    @staticmethod
    def palm_width_px(landmarks, img_w, img_h):
        a, b = landmarks[5], landmarks[17]
        return math.hypot((a.x - b.x) * img_w, (a.y - b.y) * img_h)

    def estimate(self, landmarks, img_w, img_h):
        if landmarks is None:
            self.smoothed = None
            return None
        if self.f_px is None:
            self.f_px = (img_w / 2.0) / math.tan(math.radians(self.fov_deg) / 2.0)
        w_px = self.palm_width_px(landmarks, img_w, img_h)
        if w_px < 1.0:
            return self.smoothed
        d = self.f_px * self.palm_width_cm / w_px
        self.smoothed = d if self.smoothed is None else 0.8 * self.smoothed + 0.2 * d
        return self.smoothed

    def calibrate(self, landmarks, img_w, img_h):
        if landmarks is None:
            print("[KALIBRACJA] Brak dloni w kadrze - pokaz otwarta dlon i sprobuj ponownie.")
            return
        w_px = self.palm_width_px(landmarks, img_w, img_h)
        self.f_px = w_px * self.calib_dist_cm / self.palm_width_cm
        self.calibrated = True
        self.smoothed = None
        fov = math.degrees(2 * math.atan((img_w / 2.0) / self.f_px))
        print(f"[KALIBRACJA] Dlon w {self.calib_dist_cm:.0f} cm: srodrecze {w_px:.1f} px -> "
              f"f = {self.f_px:.1f} px (poziomy kat widzenia ok. {fov:.1f} st.)")

    def source(self):
        return "kalibracja" if self.calibrated else f"FOV {self.fov_deg:.0f} st."


# Długi test [f]: zliczanie palców i komendy dla kolejnych odległości
class LongTest:
    CLASSES = [0, 1, 2, 3, 4, 5]

    def __init__(self, out_dir, distances, rounds=2, cmd_rounds=1, prep_s=2.0, measure_s=3.0,
                 task_timeout=12.0, dist_tol=0.15, gate_s=0.7, pause_s=1.2):
        self.out_dir = out_dir
        self.distances = distances
        self.rounds = rounds
        self.cmd_rounds = cmd_rounds
        self.prep_s = prep_s
        self.measure_s = measure_s
        self.task_timeout = task_timeout
        self.dist_tol = dist_tol
        self.gate_s = gate_s
        self.pause_s = pause_s
        self.on_task_start = None
        self.active = False
        self.meta = {}

    def _build_plan(self):
        plan = []
        for d in self.distances:
            for _ in range(self.rounds):
                for n in self.CLASSES:
                    plan.append({"typ": "palce", "dist": d, "polecono": n})
            for _ in range(self.cmd_rounds):
                for cmd, hint in CMD_TASKS:
                    plan.append({"typ": "komenda", "dist": d, "polecono": cmd, "sekwencja": hint})
        return plan

    def tol(self, d):
        return max(7.0, self.dist_tol * d)

    def in_range(self, dist, d):
        return dist is not None and abs(dist - d) <= self.tol(d)

    def start(self, meta):
        self.plan = self._build_plan()
        self.idx = 0
        self.active = True
        self.meta = meta
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.abspath(os.path.join(self.out_dir, f"test_{stamp}"))
        self.photo_dir = os.path.join(self.run_dir, "pomiary_palce")
        self.seq_dir = os.path.join(self.run_dir, "sekwencje_komend")
        os.makedirs(self.run_dir, exist_ok=True)
        if meta.get("zdjecia"):
            os.makedirs(self.photo_dir, exist_ok=True)
            os.makedirs(self.seq_dir, exist_ok=True)
        self.finger_steps, self.finger_frames, self.cmd_tasks = [], [], []
        self.n_finger = sum(1 for p in self.plan if p["typ"] == "palce")
        self.n_cmd = len(self.plan) - self.n_finger
        self.last_now = time.perf_counter()
        self.t0 = self.last_now
        print(f"\n=== START DLUGIEGO TESTU: odleglosci {self.distances} cm, "
              f"{self.n_finger} pomiarow palcow + {self.n_cmd} zadan komend ===")
        print(f"Wyniki zapisywane w: {self.run_dir}")
        if not meta.get("kalibracja"):
            print("[UWAGA] Brak kalibracji odleglosci [c] - odleglosci sa przyblizone (z --fov).")
        self._enter()

    def stop(self, aborted=True):
        if not self.active:
            return
        self.active = False
        item = self.plan[self.idx] if self.idx < len(self.plan) else None
        if item and item["typ"] == "palce" and self.phase == "measure" and self.step_frames:
            self._finish_step()
        self._write_results(aborted)

    def item(self):
        return self.plan[self.idx]

    def _progress(self):
        typ = self.item()["typ"]
        done = sum(1 for p in self.plan[:self.idx + 1] if p["typ"] == typ)
        return f"{done}/{self.n_finger if typ == 'palce' else self.n_cmd}"

    def _enter(self):
        it = self.item()
        self.acc = 0.0
        self.phase_t0 = time.perf_counter()
        if it["typ"] == "palce":
            self.phase = "prep"
            self.step_frames = []
            self.step_imgs = {}
            print(f"[PALCE {self._progress()}, {it['dist']} cm] Pokaz {it['polecono']} palcow")
        else:
            self.phase = "gate"
            print(f"[KOMENDA {self._progress()}, {it['dist']} cm] Wyslij {it['polecono']} ({it['sekwencja']})")

    def _advance(self):
        self.idx += 1
        if self.idx >= len(self.plan):
            self.stop(aborted=False)
        else:
            self._enter()

    def menu_allowed(self):
        return self.active and self.item()["typ"] == "komenda" and self.phase == "run"

    # Palce: przygotowanie i pomiar; komendy: odległość, wykonanie, przerwa
    def update(self, hand, count, t_det_ms, dist, img):
        if not self.active:
            return
        now = time.perf_counter()
        dt = min(now - self.last_now, 0.2)
        self.last_now = now
        it = self.item()
        ok_dist = self.in_range(dist, it["dist"])

        if it["typ"] == "palce":
            if self.phase == "prep":
                if ok_dist:
                    self.acc += dt
                if self.acc >= self.prep_s:
                    self.phase = "measure"
                    self.phase_t0 = now
            elif self.phase == "measure":
                detected = count if hand else None
                fr = {
                    "t_s": now - self.t0, "dist_cel_cm": it["dist"],
                    "dist_cm": None if dist is None else round(dist, 1),
                    "w_zakresie": int(ok_dist), "polecono": it["polecono"], "dlon": int(hand),
                    "wykryto": detected, "poprawnie": int(detected == it["polecono"]),
                    "t_det_ms": round(t_det_ms, 2),
                }
                self.step_frames.append(fr)
                if detected is not None and img is not None and self.meta.get("zdjecia"):
                    self.step_imgs[detected] = img
                if now - self.phase_t0 >= self.measure_s:
                    self._finish_step()
                    self._advance()
        else:
            if self.phase == "gate":
                self.acc = self.acc + dt if ok_dist else 0.0
                if self.acc >= self.gate_s:
                    self.phase = "run"
                    self.phase_t0 = now
                    self.events = []
                    self.task_dists = []
                    self.pending = None
                    if self.on_task_start:
                        self.on_task_start()
            elif self.phase == "run":
                if dist is not None:
                    self.task_dists.append(dist)
                if self.pending:
                    verdict, command, timing = self.pending
                    self.pending = None
                    self._finish_task(verdict, command, timing)
                elif now - self.phase_t0 > self.task_timeout:
                    self._finish_task("FN_TIMEOUT", "", {})
            elif self.phase == "pause":
                if now - self.phase_t0 >= self.pause_s:
                    self._advance()

    def on_menu_event(self, kind, opis, img):
        if self.menu_allowed() and img is not None and self.meta.get("zdjecia"):
            self.events.append({"rodzaj": kind, "opis": opis, "img": img})

    def on_command(self, command, timing):
        if not self.menu_allowed():
            return
        verdict = "TP" if command == self.item()["polecono"] else "FP"
        # Zadanie zamyka dopiero update(), żeby zdążyć zapisać zdjęcie zatwierdzenia
        self.pending = (verdict, command, timing)

    def _finish_step(self):
        it = self.item()
        frames = self.step_frames
        n = len(frames)
        hand_frames = [f for f in frames if f["dlon"]]
        counts = {}
        for f in hand_frames:
            counts[f["wykryto"]] = counts.get(f["wykryto"], 0) + 1
        # Wynik pomiaru to najczęściej wykryta liczba palców
        detected = max(counts.items(), key=lambda kv: kv[1])[0] if counts else None
        k = len(self.finger_steps) + 1
        det_txt = "-" if detected is None else str(detected)
        fname = ""
        img = self.step_imgs.get(detected)
        if img is not None:
            fname = f"d{it['dist']:03d}_pomiar{k:02d}_polecono{it['polecono']}_wykryto{det_txt}.jpg"
            if not save_jpg(os.path.join(self.photo_dir, fname), img):
                fname = ""
        dists = [f["dist_cm"] for f in frames if f["dist_cm"] is not None]
        step = {
            "pomiar": k, "dist_cel_cm": it["dist"],
            "dist_sr_cm": round(statistics.mean(dists), 1) if dists else "",
            "polecono": it["polecono"], "wykryto": det_txt,
            "poprawnie": int(detected == it["polecono"]),
            "klatki": n, "klatki_z_dlonia": len(hand_frames),
            "wykrycie_dloni_proc": round(100.0 * len(hand_frames) / n, 1),
            "poprawne_klatki_proc": round(100.0 * sum(f["poprawnie"] for f in hand_frames)
                                          / len(hand_frames), 1) if hand_frames else 0.0,
            "zdjecie": fname,
        }
        for f in frames:
            f["pomiar"] = k
        self.finger_frames.extend(frames)
        self.finger_steps.append(step)
        print(f"   -> polecono {it['polecono']}, wykryto {det_txt} "
              f"[{'OK' if step['poprawnie'] else 'BLAD'}], dlon w {step['wykrycie_dloni_proc']:.0f}% klatek")

    def _finish_task(self, verdict, command, timing):
        it = self.item()
        k = len(self.cmd_tasks) + 1
        files = []
        for j, ev in enumerate(self.events, 1):
            fname = f"d{it['dist']:03d}_zad{k:02d}_{it['polecono']}_{j}_{ev['rodzaj']}.jpg"
            if save_jpg(os.path.join(self.seq_dir, fname), ev["img"]):
                files.append(f"{fname}|{ev['rodzaj']}|{ev['opis']}")
        t_task = (time.perf_counter() - self.phase_t0) * 1000.0

        def ms(key, digits):
            return round(timing[key], digits) if timing else ""

        task = {
            "zadanie": k, "dist_cel_cm": it["dist"],
            "dist_sr_cm": round(statistics.mean(self.task_dists), 1) if self.task_dists else "",
            "polecono": it["polecono"], "sekwencja": it["sekwencja"], "otrzymano": command,
            "wynik": verdict, "t_zadania_ms": round(t_task, 1) if verdict != "FN_TIMEOUT" else "",
            "t_seq_ms": ms("t_seq_ms", 1), "t_confirm_ms": ms("t_confirm_ms", 1),
            "t_proc_ms": ms("t_proc_ms", 2), "jitter": timing.get("jitter", ""),
            "korekty": timing.get("korekty", ""),
            "zdjecia": ";".join(files),
        }
        self.cmd_tasks.append(task)
        print(f"   -> {verdict}" + (f": otrzymano {command}" if command else "")
              + (f", czas {t_task / 1000.0:.1f} s" if verdict != "FN_TIMEOUT" else ""))
        self.last_verdict = verdict
        self.phase = "pause"
        self.phase_t0 = time.perf_counter()

    def _write_results(self, aborted):
        def write(name, rows):
            if not rows:
                return
            with open(os.path.join(self.run_dir, name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for r in rows:
                    w.writerow({k: ("" if v is None else v) for k, v in r.items()})

        write("palce_pomiary.csv", self.finger_steps)
        write("palce_klatki.csv", self.finger_frames)
        write("komendy.csv", self.cmd_tasks)
        meta = dict(self.meta)
        meta.update({"przerwano": int(aborted), "odleglosci_cm": " ".join(map(str, self.distances)),
                     "tolerancja": self.dist_tol, "przygotowanie_s": self.prep_s,
                     "pomiar_s": self.measure_s, "limit_zadania_s": self.task_timeout,
                     "czas_testu_s": round(time.perf_counter() - self.t0, 1)})
        with open(os.path.join(self.run_dir, "info.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for k, v in meta.items():
                w.writerow([k, v])
        print(f"\n=== {'PRZERWANO' if aborted else 'KONIEC'} DLUGIEGO TESTU ===")
        try:
            import test_report
            test_report.generate(self.run_dir)
            print(f"Wszystkie testy razem: python test_report.py \"{os.path.abspath(self.out_dir)}\"")
        except Exception as e:
            print(f"[UWAGA] Nie udalo sie wygenerowac raportu: {e}")
            print(f"        Sprobuj: python test_report.py \"{self.run_dir}\"")

    def draw(self, img, dist):
        it = self.item()
        h, w = img.shape[:2]
        now = time.perf_counter()
        ok_dist = self.in_range(dist, it["dist"])
        dist_txt = "-" if dist is None else f"{dist:.0f}"

        cv2.rectangle(img, (w - 250, 10), (w - 10, 150), (40, 40, 40), cv2.FILLED)
        kind = "PALCE" if it["typ"] == "palce" else "KOMENDY"
        cv2.putText(img, f"{kind} {self._progress()}", (w - 240, 35), FONT, 0.6, (230, 230, 230), 2)
        dcol = (0, 220, 0) if ok_dist else (0, 0, 255)
        cv2.putText(img, f"Odleglosc: {dist_txt} cm", (w - 240, 65), FONT, 0.55, dcol, 2)
        cv2.putText(img, f"Cel: {it['dist']} +/- {self.tol(it['dist']):.0f} cm", (w - 240, 90),
                    FONT, 0.55, (230, 230, 230), 1)
        if it["typ"] == "palce":
            if self.phase == "prep":
                txt, col = f"Przygotuj {max(self.prep_s - self.acc, 0):.1f}s", (0, 200, 255)
            else:
                txt, col = f"POMIAR {max(self.measure_s - (now - self.phase_t0), 0):.1f}s", (0, 255, 0)
        else:
            if self.phase == "gate":
                txt, col = "Czekam na odleglosc", (0, 200, 255)
            elif self.phase == "run":
                txt, col = f"Czas: {max(self.task_timeout - (now - self.phase_t0), 0):.1f}s", (0, 255, 0)
            else:
                good = self.last_verdict == "TP"
                txt, col = ("OK" if good else "BLAD"), ((0, 255, 0) if good else (0, 0, 255))
        cv2.putText(img, txt, (w - 240, 125), FONT, 0.7, col, 2)

        if not ok_dist and (self.phase in ("prep", "gate")):
            closer = dist is not None and dist > it["dist"]
            hint = "" if dist is None else (" - PRZYBLIZ" if closer else " - ODSUN")
            text, col = f"DLON NA {it['dist']} cm{hint}", (0, 0, 255)
        elif it["typ"] == "palce":
            text = f"POKAZ {it['polecono']} {finger_word(it['polecono'])}"
            col = (0, 200, 255) if self.phase == "prep" else (0, 255, 0)
        else:
            text = f"WYSLIJ: {it['polecono']} ({it['sekwencja']})"
            col = (0, 255, 0) if self.phase == "run" else (200, 200, 200)
        scale, thick = 1.5, 4
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        while tw > w - 60 and scale > 0.6:
            scale -= 0.1
            thick = 3 if scale < 1.2 else 4
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        x0 = max((w - tw) // 2, 10)
        y_base = h - 60
        overlay = img.copy()
        cv2.rectangle(overlay, (x0 - 20, y_base - th - 20), (x0 + tw + 20, y_base + 20), (30, 30, 30), cv2.FILLED)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)
        cv2.putText(img, text, (x0, y_base), FONT, scale, col, thick)


# Aplikacja testowa: kamera, podgląd i obsługa klawiszy
class TestApp:
    HUDS = ["PROJEKT", "DIAGNOSTYKA"]

    def __init__(self, args, model, source):
        os.makedirs(args.out_dir, exist_ok=True)
        self.timer = ReactionTimer()
        self.publisher = FakePublisher(self.timer)
        self.actions = SwarmActions(self.publisher)
        self.cap = cv2.VideoCapture(source)
        self.detector = HandDetector(model)
        self.recorder = ResultRecorder(self.detector.detector)
        self.detector.detector = self.recorder
        self.menu = MeasuredMenu(self.actions, self.timer, hold_threshold=args.hold)
        self.distance = DistanceEstimator(args.palm_width, args.fov, args.calib_dist)
        self.test = LongTest(args.out_dir, args.distances, args.rounds, args.cmd_rounds, args.prep,
                             args.measure, args.timeout, args.dist_tol)
        self.test.on_task_start = self._reset_menu
        self.publisher.listener = self.test.on_command
        self.args = args
        self.dist_smooth = None
        self.hud = 0
        self.fps = 0.0
        self.last_t = time.perf_counter()
        self.window = "Sterowanie Gestami (TEST, bez ROS)"

    def _reset_menu(self):
        m = self.menu
        m.current_menu_level = 0
        m._reset_buffer()
        m.last_input = -1
        m.frames_held = 0
        m.armed = False

    def _start_test(self):
        d = self.distance
        meta = {
            "kalibracja": int(d.calibrated), "srodrecze_cm": d.palm_width_cm,
            "f_px": round(d.f_px, 1) if d.f_px else "", "fov_deg": d.fov_deg,
            "dist_kalibracji_cm": d.calib_dist_cm, "hold_threshold": self.args.hold,
            "zdjecia": int(self.args.photos),
            "rozdzielczosc": f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                             f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
        }
        self._reset_menu()
        self.test.start(meta)

    # Podgląd jak w gesture_control
    def draw_project_hud(self, img, data):
        menu_name, buf_text = self.menu.get_status_info()
        cv2.putText(img, f'Palce (Suma): {data["total"]}', (10, 35), FONT, 0.95, (0, 255, 0), 2)
        cv2.putText(img, f'Stan: {menu_name}', (10, 70), FONT, 0.75, (255, 100, 0), 2)
        ui_color = (0, 165, 255)
        if self.menu.current_menu_level in [31, 32, 41, 42]:
            ui_color = (0, 255, 255)
        cv2.putText(img, f'Bufor: {buf_text}', (10, 105), FONT, 0.7, ui_color, 2)
        tx, ty = self.actions.target
        cv2.putText(img, f'Cel: ({tx:.1f}, {ty:.1f})  Komenda: {self.actions.last_command}',
                    (10, img.shape[0] - 15), FONT, 0.6, (255, 255, 255), 2)

    # Podgląd diagnostyczny
    def draw_diag_hud(self, img, data, hand, t_det_ms):
        color = (0, 255, 0) if hand else (0, 0, 255)
        cv2.putText(img, f'Dlon: {"TAK" if hand else "NIE"}', (10, 35), FONT, 0.9, color, 2)
        cv2.putText(img, f'Palce: {data["total"]}', (10, 70), FONT, 0.9, (0, 255, 0), 2)
        states = self.recorder.finger_states()
        x = 10
        for name, st in zip(FINGER_NAMES, states or [False] * 5):
            c = (0, 255, 0) if st else (110, 110, 110)
            cv2.putText(img, name, (x, 100), FONT, 0.55, c, 2)
            x += 75
        cv2.putText(img, f'Suwak (kciuk-wskazujacy): {data["slider"] * 100:.0f}%', (10, 130),
                    FONT, 0.65, (255, 200, 0), 2)
        cv2.putText(img, f'T_det: {t_det_ms:.1f} ms   FPS: {self.fps:.1f}', (10, 160),
                    FONT, 0.65, (0, 255, 255), 2)
        dist_txt = f"{self.dist_smooth:.0f} cm" if self.dist_smooth is not None else "-"
        cv2.putText(img, f'Odleglosc: {dist_txt} ({self.distance.source()})', (10, 190),
                    FONT, 0.55, (255, 255, 255), 2)
        menu_name, buf_text = self.menu.get_status_info()
        cv2.putText(img, f'Menu: {menu_name} | Bufor: {buf_text}', (10, img.shape[0] - 15),
                    FONT, 0.55, (255, 255, 255), 2)

    def _menu_step(self, data, clean):
        m = self.menu
        lvl0, buf0 = m.current_menu_level, m.buffered_input
        m.update(data)
        if m.buffered_input is not None and m.buffered_input != buf0:
            n = m.buffered_input
            self.test.on_menu_event("wybor", f"Wybór: {n} {finger_word(n).lower().replace('palcow', 'palców')} "
                                             f"({MENU_PL.get(lvl0, lvl0)})", clean)
        elif buf0 is not None and m.buffered_input is None:
            dest = self.actions.last_command if lvl0 in (1, 2) else MENU_PL.get(m.current_menu_level, "")
            self.test.on_menu_event("zatwierdzenie", f"Zatwierdzenie pięścią → {dest}", clean)

    def run(self):
        if not self.cap.isOpened():
            print("Nie mozna otworzyc zrodla wideo. Sprawdz --camera.")
            return
        print("Tryb testowy bez ROS. Klawisze (w oknie podgladu): [h] HUD, [c] kalibracja, "
              "[f] dlugi test, [s] przerwij, [q] wyjscie")
        print(f"Folder wynikow: {os.path.abspath(self.args.out_dir)}")
        cv2.namedWindow(self.window)
        if self.args.auto_test:
            self._start_test()
        try:
            while True:
                ok, img = self.cap.read()
                if not ok:
                    break

                self.timer.on_frame_start()

                img = cv2.flip(img, 1)
                t0 = time.perf_counter()
                data = self.detector.process_and_count(img)
                t_det_ms = (time.perf_counter() - t0) * 1000.0
                hand = self.recorder.hand_detected()
                self.dist_smooth = self.distance.estimate(
                    self.recorder.landmarks(), img.shape[1], img.shape[0])

                now = time.perf_counter()
                inst = 1.0 / max(now - self.last_t, 1e-6)
                self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
                self.last_t = now

                # Kopia bez napisów, używana do zdjęć
                clean = img.copy() if (self.test.active and self.args.photos) else None
                if self.test.active:
                    if self.test.menu_allowed():
                        self._menu_step(data, clean)
                    self.test.update(hand, data["total"], t_det_ms, self.dist_smooth, clean)
                else:
                    self.menu.update(data)

                if self.hud == 0:
                    self.draw_project_hud(img, data)
                else:
                    self.draw_diag_hud(img, data, hand, t_det_ms)
                if self.test.active:
                    self.test.draw(img, self.dist_smooth)

                cv2.imshow(self.window, img)
                cv2.setWindowTitle(self.window, f"{self.window} - HUD: {self.HUDS[self.hud]}  "
                                                "[h] HUD [c] kalibracja [f] dlugi test [s] stop [q] wyjscie")
                key = cv2.waitKey(1) & 0xFF
                key = ord(chr(key).lower())
                if key == ord("q"):
                    break
                elif key == ord("h"):
                    self.hud = (self.hud + 1) % len(self.HUDS)
                elif key == ord("c"):
                    self.distance.calibrate(self.recorder.landmarks(), img.shape[1], img.shape[0])
                elif key == ord("f"):
                    if self.test.active:
                        print("[f] Test juz trwa ([s] aby przerwac).")
                    else:
                        self._start_test()
                elif key == ord("s"):
                    self.test.stop(aborted=True)
        except KeyboardInterrupt:
            pass
        finally:
            self.test.stop(aborted=True)
            self.cap.release()
            cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Sterowanie gestami - wersja testowa bez ROS 2.")
    p.add_argument("--model", default="hand_landmarker.task", help="Sciezka do modelu MediaPipe")
    p.add_argument("--camera", default="0", help="Indeks kamery, plik wideo lub URL")
    p.add_argument("--out-dir", default="wyniki_testow", help="Folder na wyniki testow")
    p.add_argument("--hold", type=int, default=15, help="Liczba klatek przytrzymania gestu")
    p.add_argument("--distances", default="50,75,100,125",
                   help="Odleglosci testu [cm], po przecinku (od najblizszej)")
    p.add_argument("--dist-tol", type=float, default=0.15,
                   help="Dopuszczalne odchylenie od zadanej odleglosci (ulamek, min. 7 cm)")
    p.add_argument("--rounds", type=int, default=2, help="Rundy sekwencji 0-5 palcow na odleglosc")
    p.add_argument("--cmd-rounds", type=int, default=1, help="Rundy zadan komend na odleglosc")
    p.add_argument("--prep", type=float, default=2.0, help="Czas przygotowania gestu [s]")
    p.add_argument("--measure", type=float, default=3.0, help="Czas pomiaru gestu [s]")
    p.add_argument("--timeout", type=float, default=12.0, help="Limit czasu zadania komendy [s]")
    p.add_argument("--auto-test", action="store_true", help="Uruchom dlugi test od razu po starcie")
    p.add_argument("--photos", action="store_true",
                   help="Zapisuj zdjecia pomiarow i sekwencji komend (domyslnie wylaczone)")
    p.add_argument("--palm-width", type=float, default=8.0,
                   help="Rzeczywista szerokosc srodrecza [cm] (nasada palca wskazujacego - nasada malego)")
    p.add_argument("--fov", type=float, default=60.0, help="Poziomy kat widzenia kamery [st.] (bez kalibracji)")
    p.add_argument("--calib-dist", type=float, default=50.0, help="Odleglosc dloni przy kalibracji [c] [cm]")
    args = p.parse_args()
    args.distances = [int(float(x)) for x in args.distances.split(",") if x.strip()]

    model = args.model
    if not os.path.isfile(model):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), model)
        if not os.path.isfile(alt):
            print(f"Brak pliku modelu: {args.model}")
            sys.exit(1)
        model = alt

    source = int(args.camera) if args.camera.isdigit() else args.camera
    TestApp(args, model, source).run()


if __name__ == "__main__":
    main()
