import math
import os
import platform
import sys
import time as pytime
import urllib.request
from pathlib import Path
from panda3d.core import Filename
from panda3d.core import Quat

import cv2
import mediapipe as mp
import numpy as np

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from ursina import (
    Ursina, Entity, DirectionalLight, AmbientLight,
    color, Vec3, load_model, camera, window, time, application, lerp
)
from ursina.shaders import unlit_shader


# =========================
# SETTINGS
# =========================
MODEL_COLOR = color.red
BACKGROUND_COLOR = color.black
CAM_WINDOW_NAME = "Hand Tracking Preview (Press Q to Quit)"

ROTATION_SPEED = 250.0
SMOOTHING = 5.0
MOVE_SENSITIVITY = 4.0
RESET_SPEED = 5.0

PINCH_ZOOM_OUT_THRESHOLD = 0.05
PINCH_ZOOM_IN_THRESHOLD = 0.15
ZOOM_SPEED = 1.2

GESTURE_COOLDOWN = 1.0
COMMAND_DELAY = 0.3

MAX_HANDS = 2
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.7
HAND_PRESENCE_CONFIDENCE = 0.7

# MediaPipe Tasks model bundle. Downloaded beside this script on first run.
HAND_MODEL_FILENAME = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
    "resolve/main/hand_landmarker.task"
)

# Pepper defaults (tune live)
PG_DEFAULT_ENABLED = False
PG_SPREAD = 2.5          # , / .  (smaller = closer)
PG_CLONE_SCALE = 0.65    # - / =  (smaller = smaller clones)

# Camera
NORMAL_FOV = 60
NORMAL_CAMERA_Z = -6
PEPPER_FOV = 90
PEPPER_CAMERA_Z = -18

# Orientation presets
BASE_ROT_PRESET_1 = Vec3(0, 180, 0)
BASE_ROT_PRESET_2 = Vec3(90, 180, 0)
BASE_ROT_PRESET_3 = Vec3(-90, 180, 0)
BASE_ROT_PRESET_4 = Vec3(0, 180, 90)
BASE_ROT_PRESET_5 = Vec3(0, 180, -90)

# MediaPipe's standard 21-point hand skeleton connections.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pick_glb_file(initial_dir=None):
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = askopenfilename(
        title="Select a 3D Model (.glb)",
        initialdir=initial_dir or os.getcwd(),
        filetypes=[("glTF Binary", "*.glb"), ("All files", "*.*")]
    )
    root.destroy()
    return file_path if file_path else None


def ensure_hand_model():
    """Download the MediaPipe Tasks Hand Landmarker model if it is missing."""
    model_path = Path(__file__).resolve().parent / HAND_MODEL_FILENAME

    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return str(model_path)

    print("Downloading MediaPipe Hand Landmarker model...")
    print(f"Source: {HAND_MODEL_URL}")
    try:
        request = urllib.request.Request(
            HAND_MODEL_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()

        if len(data) < 1_000_000:
            raise RuntimeError("Downloaded model file is unexpectedly small.")

        model_path.write_bytes(data)
        print(f"Hand model saved to: {model_path}")
        return str(model_path)

    except Exception as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task. Download it manually from:\n"
            f"{HAND_MODEL_URL}\n"
            f"Save it beside this Python script as {HAND_MODEL_FILENAME}."
        ) from exc


def open_camera(camera_index=0):
    """Choose a camera backend appropriate for the current operating system."""
    system = platform.system()

    if system == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    elif system == "Linux":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(camera_index)

    # Fall back to OpenCV's automatic backend if the preferred backend fails.
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open camera 0. Check camera permissions and whether "
            "another application is using the camera."
        )

    return cap


def draw_hand_landmarks(frame, landmarks):
    """Draw the 21-point hand skeleton without the removed mp.solutions API."""
    height, width = frame.shape[:2]
    points = [
        (int(lm.x * width), int(lm.y * height))
        for lm in landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (80, 220, 80), 2)

    for point in points:
        cv2.circle(frame, point, 4, (40, 100, 255), -1)


def create_hand_landmarker(model_path):
    """Create one persistent MediaPipe Tasks video-mode hand landmarker."""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def main():
    global PG_SPREAD, PG_CLONE_SCALE

    hand_model_path = ensure_hand_model()
    hand_landmarker = create_hand_landmarker(hand_model_path)
    cap = None

    try:
        cap = open_camera(0)

        app = Ursina()
        window.title = "3D Model Viewer - Gestures + Pepper Ghost"
        window.color = BACKGROUND_COLOR
        window.fullscreen = True
        window.fps_counter.enabled = False

        AmbientLight(color=color.white)
        DirectionalLight(rotation=(45, -45, 45), color=color.white)

        # Camera defaults
        camera.position = (0, 0, NORMAL_CAMERA_Z)
        camera.fov = NORMAL_FOV

        # -------------------------
        # Runtime state
        # -------------------------
        master = None
        clones = []  # [top, right, bottom, left]
        pepper_mode = PG_DEFAULT_ENABLED

        base_model_scale = Vec3(1, 1, 1)
        model_zoom_mult = 1.0
        base_rotation = BASE_ROT_PRESET_1

        rotation_locked = False
        last_toggle_time = 0.0
        gesture_stable_time = 0.0
        last_gesture_type = "none"
        target_pos = Vec3(0, 0, 0)

        loaded_model_name = ""
        loaded_model_fullpath = ""

        # Monotonic timestamp required by MediaPipe Tasks VIDEO mode.
        last_frame_timestamp_ms = -1

        # -------------------------
        # Gesture helpers
        # -------------------------
        def count_fingers(landmarks):
            tips = [8, 12, 16, 20]
            count = 0
            for tip in tips:
                if landmarks[tip].y < landmarks[tip - 2].y:
                    count += 1
            if abs(landmarks[4].x - landmarks[2].x) > 0.05:
                count += 1
            return count

        def is_only_index(landmarks):
            index_up = landmarks[8].y < landmarks[6].y
            middle_down = landmarks[12].y > landmarks[10].y
            ring_down = landmarks[16].y > landmarks[14].y
            pinky_down = landmarks[20].y > landmarks[18].y
            thumb_tucked = abs(landmarks[4].x - landmarks[2].x) < 0.05
            return (
                index_up and middle_down and ring_down and pinky_down
                and thumb_tucked
            )

        def is_peace_sign(landmarks):
            index_up = landmarks[8].y < landmarks[6].y
            middle_up = landmarks[12].y < landmarks[10].y
            ring_down = landmarks[16].y > landmarks[14].y
            pinky_down = landmarks[20].y > landmarks[18].y
            return index_up and middle_up and ring_down and pinky_down

        # -------------------------
        # Model load helpers
        # -------------------------
        def load_glb(filepath):
            model_path = Path(filepath).resolve()

            if not model_path.is_file():
                raise FileNotFoundError(f"Model file not found: {model_path}")

            print(f"Loading GLB: {model_path}")
            print(f"File size: {model_path.stat().st_size:,} bytes")

            model = application.base.loader.loadModel(
                Filename.fromOsSpecific(str(model_path)))

            if model is None:
                raise RuntimeError(f"Failed to load model: {model_path}")

            return model, model_path.name

        def fit_entity(ent: Entity):
            """Center origin + normalize scale."""
            try:
                min_pt, max_pt = ent.model.getTightBounds()
                center = (min_pt + max_pt) * 0.5
                ent.origin = center
                max_dim = max(
                    max_pt.x - min_pt.x,
                    max_pt.y - min_pt.y,
                    max_pt.z - min_pt.z
                ) or 1.0
                ent.scale = 2.0 / float(max_dim)
            except Exception:
                pass

            if not isinstance(ent.scale, Vec3):
                ent.scale = Vec3(ent.scale, ent.scale, ent.scale)

        # -------------------------
        # Camera / Pepper
        # -------------------------
        def set_camera_mode():
            if pepper_mode:
                camera.fov = PEPPER_FOV
                camera.position = Vec3(0, 0, PEPPER_CAMERA_Z)
                camera.look_at(Vec3(0, 0, 0))
            else:
                camera.fov = NORMAL_FOV
                camera.position = Vec3(0, 0, NORMAL_CAMERA_Z)
                if master:
                    camera.look_at(master)

        def destroy_clones():
            nonlocal clones
            for clone in clones:
                try:
                    clone.disable()
                    clone.destroy()
                except Exception:
                    pass
            clones = []

        def create_clones_fresh():
            """
            Each clone loads its own model instance rather than reusing
            master.model, avoiding shared NodePath/culling problems.
            """
            nonlocal clones
            destroy_clones()
            if not loaded_model_fullpath:
                return

            models = [
                load_glb(loaded_model_fullpath)[0]
                for _ in range(4)
            ]

            clones = [
                Entity(model=models[0], shader=unlit_shader),
                Entity(model=models[1], shader=unlit_shader),
                Entity(model=models[2], shader=unlit_shader),
                Entity(model=models[3], shader=unlit_shader),
            ]

            for clone in clones:
                fit_entity(clone)
                clone.visible = True

            sync_clones()

        def sync_clones():
            if not pepper_mode or not clones or master is None:
                return

            clones[0].position = Vec3(0, PG_SPREAD, 0)
            clones[1].position = Vec3(PG_SPREAD, 0, 0)
            clones[2].position = Vec3(0, -PG_SPREAD, 0)
            clones[3].position = Vec3(-PG_SPREAD, 0, 0)

            scale_value = (base_model_scale * model_zoom_mult) * PG_CLONE_SCALE
            for clone in clones:
                clone.scale = scale_value
                clone.visible = True

            rx = master.rotation_x
            ry = master.rotation_y
            rz = base_rotation.z

            horizontal_delta = ry - base_rotation.y
            vertical_delta = rx - base_rotation.x

            # Build rotations around fixed world axes
            qx = Quat()
            qx.setFromAxisAngle(vertical_delta, Vec3(1, 0, 0))

            qy = Quat()
            qy.setFromAxisAngle(horizontal_delta, Vec3(0, 1, 0))

            # TOP clone
            clones[0].rotation = Vec3(
                base_rotation.x,
                -base_rotation.y,
                rz
            )
            base_q = clones[0].getQuat()
            clones[0].setQuat(qy.conjugate() * qx * base_q)

            # RIGHT clone
            clones[1].rotation = Vec3(
                base_rotation.x + 270,
                base_rotation.y + 90,
                rz
            )
            base_q = clones[1].getQuat()
            clones[1].setQuat(qy.conjugate() * qx * base_q)

            # BOTTOM clone
            clones[2].rotation = Vec3(
                -base_rotation.x,
                base_rotation.y + 180,
                rz + 180
            )
            base_q = clones[2].getQuat()
            clones[2].setQuat(qy.conjugate() * qx * base_q)

            # LEFT clone
            clones[3].rotation = Vec3(
                base_rotation.x + 270,
                base_rotation.y + 270,
                rz
            )
            base_q = clones[3].getQuat()
            clones[3].setQuat(qy.conjugate() * qx * base_q)


        def set_pepper(enabled: bool):
            nonlocal pepper_mode
            pepper_mode = enabled
            set_camera_mode()

            if master is None:
                return

            if pepper_mode:
                master.visible = False
                create_clones_fresh()
                print(
                    f"PepperGhost=ON | clones={len(clones)} | "
                    f"spread={PG_SPREAD:.2f} | clone_scale={PG_CLONE_SCALE:.2f}"
                )
            else:
                destroy_clones()
                master.visible = True
                master.position = Vec3(0, 0, 0)
                camera.look_at(master)
                print("PepperGhost=OFF")

        # -------------------------
        # Swap model
        # -------------------------
        def swap_model(filepath):
            nonlocal master, base_model_scale, model_zoom_mult
            nonlocal target_pos, loaded_model_name, loaded_model_fullpath

            try:
                model, model_file = load_glb(filepath)
            except Exception as exc:
                print(f"ERROR loading model: {exc}")
                return

            loaded_model_fullpath = filepath
            loaded_model_name = model_file

            destroy_clones()
            if master:
                try:
                    master.disable()
                    master.destroy()
                except Exception:
                    pass
                master = None

            master = Entity(
                model=model,
                position=(0, 0, 0),
                rotation=base_rotation,
                scale=1.0,
                shader=unlit_shader,
            )
            fit_entity(master)

            base_model_scale = master.scale
            model_zoom_mult = 1.0
            master.scale = base_model_scale * model_zoom_mult
            target_pos = Vec3(0, 0, 0)

            set_camera_mode()
            camera.look_at(master)

            if pepper_mode:
                set_pepper(True)
            else:
                master.visible = True

            print(f"Loaded: {filepath}")

        # -------------------------
        # Start
        # -------------------------
        initial_path = sys.argv[1] if len(sys.argv) > 1 else None
        if not initial_path:
            initial_path = pick_glb_file()
        if not initial_path:
            print("No model selected. Exiting.")
            return

        swap_model(initial_path)
        set_pepper(PG_DEFAULT_ENABLED)

        # -------------------------
        # Input
        # -------------------------
        def input(key):
            nonlocal rotation_locked, model_zoom_mult
            nonlocal target_pos, base_rotation
            global PG_SPREAD, PG_CLONE_SCALE

            if key in ("q", "Q"):
                application.quit()
                return

            if key == "space":
                rotation_locked = not rotation_locked
                return

            if key in ("p", "P"):
                set_pepper(not pepper_mode)
                return

            if key in ("m", "M"):
                new_path = pick_glb_file()
                if new_path:
                    swap_model(new_path)
                return

            if key in ("r", "R"):
                model_zoom_mult = 1.0
                target_pos = Vec3(0, 0, 0)
                if master:
                    master.rotation = base_rotation
                    master.scale = base_model_scale * model_zoom_mult
                if pepper_mode:
                    sync_clones()
                return

            # Live Pepper tuning
            if key == ",":
                PG_SPREAD = clamp(PG_SPREAD - 0.25, 0.25, 30.0)
                if pepper_mode:
                    sync_clones()
                print(f"PG_SPREAD={PG_SPREAD:.2f}")
                return

            if key == ".":
                PG_SPREAD = clamp(PG_SPREAD + 0.25, 0.25, 30.0)
                if pepper_mode:
                    sync_clones()
                print(f"PG_SPREAD={PG_SPREAD:.2f}")
                return

            if key == "-":
                PG_CLONE_SCALE = clamp(PG_CLONE_SCALE - 0.05, 0.05, 5.0)
                if pepper_mode:
                    sync_clones()
                print(f"PG_CLONE_SCALE={PG_CLONE_SCALE:.2f}")
                return

            if key == "=":
                PG_CLONE_SCALE = clamp(PG_CLONE_SCALE + 0.05, 0.05, 5.0)
                if pepper_mode:
                    sync_clones()
                print(f"PG_CLONE_SCALE={PG_CLONE_SCALE:.2f}")
                return

            # Orientation presets
            if key == "1":
                base_rotation = BASE_ROT_PRESET_1
            elif key == "2":
                base_rotation = BASE_ROT_PRESET_2
            elif key == "3":
                base_rotation = BASE_ROT_PRESET_3
            elif key == "4":
                base_rotation = BASE_ROT_PRESET_4
            elif key == "5":
                base_rotation = BASE_ROT_PRESET_5
            else:
                return

            if master:
                master.rotation = base_rotation
            if pepper_mode:
                sync_clones()

        import __main__
        __main__.input = input

        # -------------------------
        # Update loop
        # -------------------------
        def update():
            global PG_SPREAD, PG_CLONE_SCALE
            nonlocal model_zoom_mult, rotation_locked, last_toggle_time
            nonlocal target_pos, gesture_stable_time, last_gesture_type
            nonlocal last_frame_timestamp_ms

            # Keep the model animation separate from camera processing.
            # A failed/missing GLB must NOT stop the webcam preview.
            if master is not None:
                if not pepper_mode:
                    if not rotation_locked:
                        target_pos = lerp(
                            target_pos,
                            Vec3(0, 0, 0),
                            time.dt * RESET_SPEED
                        )
                    master.position = lerp(
                        master.position,
                        target_pos,
                        time.dt * SMOOTHING
                    )
                else:
                    master.position = Vec3(0, 0, 0)

            # Camera capture runs every Ursina frame, even without a model.
            ret, frame = cap.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)

            timestamp_ms = max(
                int(pytime.perf_counter() * 1000),
                last_frame_timestamp_ms + 1
            )
            last_frame_timestamp_ms = timestamp_ms

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )
            results = hand_landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if results.hand_landmarks:
                for i, landmarks in enumerate(results.hand_landmarks):
                    draw_hand_landmarks(frame, landmarks)

                    # Gesture controls require a successfully loaded model.
                    if master is None:
                        continue

                    handedness = results.handedness[i][0].category_name
                    side = "Left" if handedness == "Right" else "Right"

                    if side == "Right":
                        current_gesture = "none"
                        if is_peace_sign(landmarks):
                            current_gesture = "peace"
                        elif is_only_index(landmarks):
                            current_gesture = "index"
                        elif count_fingers(landmarks) == 5:
                            current_gesture = "five"

                        if current_gesture == last_gesture_type:
                            gesture_stable_time += time.dt
                        else:
                            gesture_stable_time = 0.0
                            last_gesture_type = current_gesture

                        if gesture_stable_time > COMMAND_DELAY:
                            if current_gesture == "peace":
                                if pytime.time() - last_toggle_time > GESTURE_COOLDOWN:
                                    rotation_locked = not rotation_locked
                                    last_toggle_time = pytime.time()

                            if not rotation_locked and current_gesture == "index":
                                master.rotation_y = lerp(
                                    master.rotation_y,
                                    base_rotation.y
                                    + (0.5 - landmarks[8].x) * ROTATION_SPEED,
                                    time.dt * SMOOTHING
                                )
                                master.rotation_x = lerp(
                                    master.rotation_x,
                                    base_rotation.x
                                    + (landmarks[8].y - 0.5) * ROTATION_SPEED,
                                    time.dt * SMOOTHING
                                )

                            elif (
                                rotation_locked
                                and current_gesture == "five"
                                and not pepper_mode
                            ):
                                target_pos.x = (
                                    landmarks[9].x - 0.5
                                ) * MOVE_SENSITIVITY
                                target_pos.y = (
                                    0.5 - landmarks[9].y
                                ) * MOVE_SENSITIVITY

                    if side == "Left" and rotation_locked:
                        distance = math.dist(
                            (landmarks[4].x, landmarks[4].y),
                            (landmarks[8].x, landmarks[8].y)
                        )

                        if distance < PINCH_ZOOM_OUT_THRESHOLD:
                            model_zoom_mult -= ZOOM_SPEED * time.dt
                        elif distance > PINCH_ZOOM_IN_THRESHOLD:
                            model_zoom_mult += ZOOM_SPEED * time.dt

                        model_zoom_mult = clamp(model_zoom_mult, 0.4, 4.0)
                        master.scale = base_model_scale * model_zoom_mult

            if pepper_mode and master is not None:
                sync_clones()

            cv2.putText(
                frame,
                f"Model:{loaded_model_name or 'None'} | "
                f"Pepper:{'ON' if pepper_mode else 'OFF'} | "
                f"Spread:{PG_SPREAD:.2f} | CloneScale:{PG_CLONE_SCALE:.2f}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2
            )
            cv2.imshow(CAM_WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("p"), ord("P")):
                set_pepper(not pepper_mode)
            elif key in (ord("q"), ord("Q")):
                application.quit()
            elif key == ord(","):
                PG_SPREAD = clamp(PG_SPREAD - 0.25, 0.25, 30.0)
                if pepper_mode and master is not None:
                    sync_clones()
                print(f"PG_SPREAD={PG_SPREAD:.2f}")
            elif key == ord("."):
                PG_SPREAD = clamp(PG_SPREAD + 0.25, 0.25, 30.0)
                if pepper_mode and master is not None:
                    sync_clones()
                print(f"PG_SPREAD={PG_SPREAD:.2f}")
            elif key == ord("-"):
                PG_CLONE_SCALE = clamp(PG_CLONE_SCALE - 0.05, 0.05, 5.0)
                if pepper_mode and master is not None:
                    sync_clones()
                print(f"PG_CLONE_SCALE={PG_CLONE_SCALE:.2f}")
            elif key in (ord("="), ord("+")):
                PG_CLONE_SCALE = clamp(PG_CLONE_SCALE + 0.05, 0.05, 5.0)
                if pepper_mode and master is not None:
                    sync_clones()
                print(f"PG_CLONE_SCALE={PG_CLONE_SCALE:.2f}")

        __main__.update = update

        try:
            app.run()
        finally:
            cv2.destroyAllWindows()

    finally:
        if cap is not None:
            cap.release()
        hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
