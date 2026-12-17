# smart-class
Smart AI-Powered Classroom Assistant Robot
Single-file starter for Raspberry Pi 5.

IMPORTANT:
- Starts in SIMULATION mode. It will NOT activate motors or GPIO.
- Hardware mode must remain disabled until the real wiring and GPIO pins
  are checked on the physical robot.
- Face module below detects faces; it does not identify students by name.
- Forgotten-item detection requires a trained YOLO model and a classroom rule.
"""

from datetime import datetime

# -------------------- CONFIGURATION --------------------

HARDWARE_MODE = False

# BCM GPIO numbering. Fill only after checking the actual wiring.
MOTOR_LEFT_IN1 = None
MOTOR_LEFT_IN2 = None
MOTOR_RIGHT_IN1 = None
MOTOR_RIGHT_IN2 = None

# From the project meeting notes:
ENA_PIN = 12  # BCM GPIO12 / physical pin 32
ENB_PIN = 13  # BCM GPIO13 / physical pin 33

# Confirm actual trigger wire. ECHO in the notes is BCM GPIO6 through divider.
ULTRASONIC_TRIGGER_PIN = None
ULTRASONIC_ECHO_PIN = 6

# Confirm actual servo signal wire before use.
SERVO_PIN = None

CAMERA_INDEX = 0
OBSTACLE_STOP_DISTANCE_CM = 20


# -------------------- HARDWARE CONTROL --------------------

class RobotHardware:
    def _init_(self, hardware_mode=False):
        self.hardware_mode = hardware_mode
        self.left_dir = self.right_dir = None
        self.left_pwm = self.right_pwm = None
        self.distance_sensor = None
        self.servo = None

        if not hardware_mode:
            print("[SIMULATION] GPIO hardware is not activated.")
            return

        required = {
            "MOTOR_LEFT_IN1": MOTOR_LEFT_IN1,
            "MOTOR_LEFT_IN2": MOTOR_LEFT_IN2,
            "MOTOR_RIGHT_IN1": MOTOR_RIGHT_IN1,
            "MOTOR_RIGHT_IN2": MOTOR_RIGHT_IN2,
            "ULTRASONIC_TRIGGER_PIN": ULTRASONIC_TRIGGER_PIN,
            "SERVO_PIN": SERVO_PIN,
        }
        missing = [name for name, pin in required.items() if pin is None]
        if missing:
            raise RuntimeError(
                "Set verified BCM pin numbers before hardware mode: "
                + ", ".join(missing)
            )

        try:
            from gpiozero import (
                DigitalOutputDevice, PWMOutputDevice,
                DistanceSensor, AngularServo
            )
        except ImportError as exc:
            raise RuntimeError(
                "Install gpiozero in the Raspberry Pi Python environment."
            ) from exc

        self.left_dir = (
            DigitalOutputDevice(MOTOR_LEFT_IN1),
            DigitalOutputDevice(MOTOR_LEFT_IN2)
        )
        self.right_dir = (
            DigitalOutputDevice(MOTOR_RIGHT_IN1),
            DigitalOutputDevice(MOTOR_RIGHT_IN2)
        )
        self.left_pwm = PWMOutputDevice(ENA_PIN)
        self.right_pwm = PWMOutputDevice(ENB_PIN)
        self.distance_sensor = DistanceSensor(
            echo=ULTRASONIC_ECHO_PIN,
            trigger=ULTRASONIC_TRIGGER_PIN,
            max_distance=2.0
        )
        self.servo = AngularServo(SERVO_PIN, min_angle=-90, max_angle=90)

    def _set_direction(self, pair, forward=True):
        if forward:
            pair[0].on()
            pair[1].off()
        else:
            pair[0].off()
            pair[1].on()

    def forward(self, speed=0.30):
        if not self.hardware_mode:
            print("[SIM] Moving forward")
            return
        self._set_direction(self.left_dir, True)
        self._set_direction(self.right_dir, True)
        self.left_pwm.value = speed
        self.right_pwm.value = speed

    def backward(self, speed=0.30):
        if not self.hardware_mode:
            print("[SIM] Moving backward")
            return
        self._set_direction(self.left_dir, False)
        self._set_direction(self.right_dir, False)
        self.left_pwm.value = speed
        self.right_pwm.value = speed

    def stop(self):
        if not self.hardware_mode:
            print("[SIM] Motors stopped")
            return
        self.left_pwm.value = 0
        self.right_pwm.value = 0
        for pair in (self.left_dir, self.right_dir):
            pair[0].off()
            pair[1].off()

    def distance_cm(self):
        if not self.hardware_mode:
            return 100.0
        return round(self.distance_sensor.distance * 100, 1)

    def servo_angle(self, angle):
        if not -90 <= angle <= 90:
            raise ValueError("Servo angle must be between -90 and 90 degrees.")
        if self.hardware_mode:
            self.servo.angle = angle
        else:
            print(f"[SIM] Servo angle set to {angle} degrees")

    def cleanup(self):
        self.stop()
        if self.hardware_mode:
            devices = [
                self.left_pwm, self.right_pwm,
                self.distance_sensor, self.servo
            ]
            for device in devices:
                if device is not None:
                    device.close()
            for pair in (self.left_dir, self.right_dir):
                if pair:
                    pair[0].close()
                    pair[1].close()


# -------------------- CAMERA --------------------

def camera_test(output_file="camera_test.jpg"):
    """Capture one frame from a USB camera using OpenCV."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python to use the camera.") from exc

    camera = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera. Check USB connection/index.")
        success, frame = camera.read()
        if not success:
            raise RuntimeError("Camera did not return an image.")
        cv2.imwrite(output_file, frame)
        print(f"Camera image saved as {output_file}")
    finally:
        camera.release()


# -------------------- FACE ATTENDANCE --------------------

def detect_faces(image_path):
    """Detect faces in an image. This is NOT identity recognition."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python to use face detection.") from exc

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, 1.1, 5)
    print(f"Detected {len(faces)} face(s).")
    print("Note: face detection does not identify a student's name.")
    return len(faces)


def record_attendance(student_id, status="Present",
                      output_file="attendance.csv"):
    """Save an attendance record to a CSV file."""
    import csv
    from pathlib import Path

    file_path = Path(output_file)
    new_file = not file_path.exists()

    with file_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["student_id", "date_time", "status"])
        writer.writerow([
            student_id,
            datetime.now().isoformat(timespec="seconds"),
            status
        ])
    print(f"Attendance recorded for {student_id}.")


# -------------------- FORGOTTEN ITEMS --------------------

def detect_classroom_items(image_path, model_path):
    """
    Run a trained YOLO model on an image.
    A model alone cannot determine whether an object was forgotten.
    A time-based classroom rule must be added and tested.
    """
    from pathlib import Path

    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}. "
            "A trained classroom-item model is required."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics to run YOLO.") from exc

    model = YOLO(model_path)
    results = model.predict(source=image_path, show=False)
    print(f"YOLO processed {len(results)} result frame(s).")
    print(
        "Review detections and apply a rule to decide whether an item "
        "was left behind."
    )
    return results


# -------------------- HELP BUTTON / NOTIFICATIONS --------------------

def send_notification(message):
    """Current notification implementation: print to terminal."""
    print(f"[NOTIFICATION {datetime.now().isoformat(timespec='seconds')}] {message}")


# -------------------- MAIN PROGRAM --------------------

def main():
    robot = RobotHardware(HARDWARE_MODE)
    try:
        print("=" * 55)
        print("SMART AI-POWERED CLASSROOM ASSISTANT ROBOT")
        print("Started:", datetime.now().isoformat(timespec="seconds"))
        print("=" * 55)

        distance = robot.distance_cm()
        print(f"Ultrasonic distance: {distance} cm")

        if distance < OBSTACLE_STOP_DISTANCE_CM:
            robot.stop()
            send_notification("Obstacle detected. Robot stopped.")
        else:
            print("Path is clear in this demo.")
            # Keep movement disabled in simulation and do not run unattended.
            if HARDWARE_MODE:
                robot.forward(0.25)
                robot.stop()

        print("\nAvailable functions:")
        print("- Motor movement and stop")
        print("- Ultrasonic distance reading")
        print("- USB camera capture: camera_test()")
        print("- Face detection: detect_faces('image.jpg')")
        print("- Attendance CSV: record_attendance('student_001')")
        print("- YOLO item detection: detect_classroom_items(image, model)")
        print("- Help notification: send_notification('Help requested')")

        print("\nDemo completed. Hardware and AI features require real testing.")
    finally:
        robot.cleanup()


if _name_ == "_main_":
    main()
