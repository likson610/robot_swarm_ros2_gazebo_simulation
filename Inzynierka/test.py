import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandDetector:
    """Klasa obsługująca detekcję dłoni i zliczanie palców za pomocą MediaPipe."""

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17), (5, 17)
    ]
    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_KNUCKLES = [6, 10, 14, 18]

    def __init__(self, model_path='hand_landmarker.task'):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process_and_count(self, img):
        """Przetwarza obraz, rysuje szkielety i zwraca łączną liczbę wystawionych palców."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        detection_result = self.detector.detect(mp_image)

        total_fingers = 0

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                points = []
                for landmark in hand_landmarks:
                    x = int(landmark.x * img.shape[1])
                    y = int(landmark.y * img.shape[0])
                    points.append((x, y))

                # Rysowanie punktów i połączeń
                for p1, p2 in self.HAND_CONNECTIONS:
                    cv2.line(img, points[p1], points[p2], (0, 255, 0), 2)
                for x, y in points:
                    cv2.circle(img, (x, y), 5, (0, 0, 255), cv2.FILLED)

                hand_fingers = 0
                # Sprawdzanie palców od wskazującego do małego
                for tip, knuckle in zip(self.FINGER_TIPS, self.FINGER_KNUCKLES):
                    if points[tip][1] < points[knuckle][1]:
                        hand_fingers += 1

                # Sprawdzanie kciuka (z uwzględnieniem odwrócenia lustrzanego obrazu)
                if abs(points[4][0] - points[17][0]) > abs(points[3][0] - points[17][0]):
                    hand_fingers += 1

                total_fingers += hand_fingers

        return total_fingers


class GestureMenu:
    """Maszyna stanów obsługująca logikę menu sterowanego gestami."""

    MENU_NAMES = {0: "Main Menu", 1: "Formations", 2: "Movement Menu", 3: "Parameters"}

    def __init__(self, hold_threshold=15):
        self.current_menu_level = 0
        self.buffered_fingers = None
        self.last_fingers = -1
        self.frames_held = 0
        self.hold_threshold = hold_threshold

    def update(self, total_fingers):
        """Aktualizuje stan na podstawie liczby palców (debouncing i komendy)."""
        if total_fingers == self.last_fingers:
            self.frames_held += 1
        else:
            self.frames_held = 0
            self.last_fingers = total_fingers

        if self.frames_held > self.hold_threshold:
            # 1. Buforowanie komendy (1-5 palców)
            if total_fingers in [1, 2, 3, 4, 5]:
                if self.buffered_fingers != total_fingers:
                    self.buffered_fingers = total_fingers
                    print(f"[BUFFER] Command Ready: {self.buffered_fingers}")

            # 2. Zatwierdzanie komendy "ENTER"
            elif total_fingers == 0 and self.buffered_fingers is not None:
                self._execute_command()

    def _execute_command(self):
        """Prywatna metoda wykonująca akcję na podstawie zbuforowanej komendy i poziomu menu."""

        # Niezależnie od poziomu, 5 palców to WSTECZ/RESET
        if self.buffered_fingers == 5:
            self.current_menu_level = 0
            print(">>>Back to Main Menu")

        # Jesteśmy w MENU GŁÓWNYM
        elif self.current_menu_level == 0:
            if self.buffered_fingers == 1:
                self.current_menu_level = 1
                print(">>> Formation Menu")
            elif self.buffered_fingers == 2:
                self.current_menu_level = 2
                print(">>> Movement Menu")
            elif self.buffered_fingers == 3:
                self.current_menu_level = 3
                print(">>> Parameter Menu")
            elif self.buffered_fingers == 4:
                print(">>> Not Used Yet")

        # Formacje
        elif self.current_menu_level == 1:
            if self.buffered_fingers == 1:
                print(">>> Formation: In Line")
            elif self.buffered_fingers == 2:
                print(">>> Formation: V shape")
            elif self.buffered_fingers == 3:
                print(">>> Formation: Circle")
            elif self.buffered_fingers == 4:
                print(">>> Formation: Swarm dispersal")

        # Ruch
        elif self.current_menu_level == 2:
            if self.buffered_fingers == 1:
                print(">>> Movement: Forward/Start")
            elif self.buffered_fingers == 2:
                print(">>> Movement: Stop")
            elif self.buffered_fingers == 3:
                print(">>> Movement: Follow")
            elif self.buffered_fingers == 4:
                print(">>> Movement: Restart to base")

        # Parameters
        #TODO: zmienić na suwaki ???
        elif self.current_menu_level == 3:
            if self.buffered_fingers == 1:
                print(">>> Parameters: Increase the distance")
            elif self.buffered_fingers == 2:
                print(">>> Parameters: Decrease the distance")
            elif self.buffered_fingers == 3:
                print(">>> Parameters: Increase speed")
            elif self.buffered_fingers == 4:
                print(">>> Parameters: Decrease speed")

        # Czyszczenie bufora i reset timera po wykonaniu akcji
        self.buffered_fingers = None
        self.frames_held = 0

    def get_status_info(self):
        """Zwraca obecną nazwę menu i zawartość bufora na potrzeby UI."""
        menu_name = self.MENU_NAMES.get(self.current_menu_level, "Unknown")
        buffered_text = str(self.buffered_fingers) if self.buffered_fingers is not None else "None"
        return menu_name, buffered_text


class GestureApp:
    """Główna klasa aplikacji integrująca kamerę, detekcję i menu."""

    def __init__(self, model_path='hand_landmarker.task', camera_index=0):
        self.cap = cv2.VideoCapture(camera_index)
        self.detector = HandDetector(model_path)
        self.menu = GestureMenu()

    def run(self):
        print("System started")
        print(">>> Main Menu")

        while True:
            success, img = self.cap.read()
            if not success:
                print("Camera Error")
                break

            # Odbicie lustrzane obrazu
            img = cv2.flip(img, 1)

            # Przetwarzanie obrazu i liczenie palców
            total_fingers = self.detector.process_and_count(img)

            # Aktualizacja maszyny stanów menu
            self.menu.update(total_fingers)

            # Pobranie informacji do wyświetlenia
            menu_name, buf_text = self.menu.get_status_info()

            # Rysowanie interfejsu
            cv2.putText(img, f'Fingers: {total_fingers}', (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img, f'State: {menu_name}', (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img, f'Buffer:  {buf_text}', (200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

            # Wyświetlanie klatki
            cv2.imshow("Camera", img)

            # Zakończenie programu klawiszem 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Uruchomienie aplikacji
    app = GestureApp(model_path='hand_landmarker.task')
    app.run()