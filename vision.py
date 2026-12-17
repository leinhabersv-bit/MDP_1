"""
vision.py  -  Smart Waste Segregator, CSE AI/ML #2 (Vision & QA)

WHAT THIS FILE DOES
  1. Captures a stable, cropped photo of the inspection tray from the fixed camera.
  2. Runs the exported TensorFlow Lite model (or a MOCK model until the real one is ready).
  3. Applies the decision rules from page 8 of the team notebook (confidence threshold,
     OTHER rejection, failure handling, conductivity rules).
  4. Returns a destination and a reason to Core's main.py.

HOW CORE USES IT (the agreed Day-1 interface)
    from vision import classify
    result = classify(moisture_raw)      # moisture_raw = int from "ITEM,001,420", or None
    result["destination"]                # "WET" / "PLASTIC" / "PAPER" / "METAL" / "REJECT"

    Keys in result:
      label         "ORGANIC" | "PLASTIC" | "PAPER" | "METAL" | "OTHER" | "NONE" (NONE = no prediction)
      confidence    0.0 - 1.0
      destination   "WET" | "PLASTIC" | "PAPER" | "METAL" | "REJECT"
      reason        short explanation, safe to show on the dashboard
      ok            False when a camera/model failure forced REJECT
      probe_status  "CONDUCTIVE" | "NOT_CONDUCTIVE_OR_NO_CONTACT" | "MISSING" | "INVALID"
      moisture_raw  the value that was passed in
      mock          True while the mock model is in use (results are NOT real)
      probabilities {label: probability} for every class
      image_path    where the captured photo was saved ("" if not saved)
      vision_ms     time spent inside classify(), in milliseconds

  classify() never raises an exception. Any problem becomes destination "REJECT", ok=False.
  Core still decides whether the mechanism is in a safe state before acting on REJECT.

COMMAND-LINE TOOLS (run from the folder that contains this file)
    python vision.py --list-cameras     find which camera number is the tray camera
    python vision.py --setup-crop       draw the tray area once; saved into vision_config.json
    python vision.py --preview          live view with predictions (press Q to quit)
    python vision.py --once 420         run classify(420) once and print the result
    python vision.py --once             run classify(None) once (no probe reading)

All settings live in vision_config.json next to this file.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime

import cv2
from PIL import Image
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "vision_config.json")

VALID_LABELS = ["ORGANIC", "PLASTIC", "PAPER", "METAL", "OTHER"]
LABEL_TO_DESTINATION = {
    "ORGANIC": "WET",
    "PLASTIC": "PLASTIC",
    "PAPER": "PAPER",
    "METAL": "METAL",
}
REJECT = "REJECT"
DESTINATIONS = ["WET", "PLASTIC", "PAPER", "METAL", REJECT]

PROBE_CONDUCTIVE = "CONDUCTIVE"
PROBE_NOT_CONDUCTIVE = "NOT_CONDUCTIVE_OR_NO_CONTACT"
PROBE_MISSING = "MISSING"
PROBE_INVALID = "INVALID"

DEFAULT_CONFIG = {
    "camera_index": 0,
    "camera_width": 1280,
    "camera_height": 720,
    "crop": None,
    "warmup_frames": 5,
    "stable_frames_needed": 4,
    "stable_diff_threshold": 4.0,
    "stable_timeout_s": 3.0,
    "min_brightness": 25,
    "use_mock_camera": False,
    "use_mock_model": True,
    "model_path": "models/model.tflite",
    "labels_path": "models/labels.txt",
    "color_order": "RGB",
    "normalization": "minus1_to_1",
    "resize_mode": "center_crop",
    "confidence_threshold": 0.70,
    "probe": {
        "wet_reading_is_low": True,
        "conductive_threshold": 600,
        "valid_min": 0,
        "valid_max": 1023,
        "contamination_rule_enabled": False,
    },
    "save_captures": True,
    "captures_folder": "captures",
    "log_file": "vision_log.csv",
}

_config = None
_camera = None
_model = None


class VisionError(Exception):
    """A camera or model problem. classify() turns it into a REJECT."""


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
def load_config():
    """Read vision_config.json on top of the defaults above."""
    global _config
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # independent copy of the defaults
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            user = json.load(f)
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    _config = cfg
    return cfg


def get_config():
    return _config if _config is not None else load_config()


def update_config_file(key, value):
    """Change one setting inside vision_config.json without touching the others."""
    data = {}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[key] = value
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    load_config()


def abs_path(path):
    """Paths in the config are relative to this file's folder."""
    return path if os.path.isabs(path) else os.path.join(HERE, path)


# ----------------------------------------------------------------------------
# Image file helpers (work with any folder name, including non-English characters)
# ----------------------------------------------------------------------------
def imread_any(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_any(path, image):
    ok, buf = cv2.imencode(".jpg", image)
    if ok:
        buf.tofile(path)
    return ok


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
def _open_capture(index):
    if sys.platform.startswith("win"):
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)  # opens faster on Windows
    return cv2.VideoCapture(index)


def open_camera():
    global _camera
    if _camera is not None and _camera.isOpened():
        return _camera
    cfg = get_config()
    cam = _open_capture(int(cfg["camera_index"]))
    if not cam.isOpened():
        cam.release()
        raise VisionError(f"CAMERA_NOT_FOUND (index {cfg['camera_index']})")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["camera_width"]))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["camera_height"]))
    _camera = cam
    return cam


def close_camera():
    global _camera
    if _camera is not None:
        _camera.release()
    _camera = None


def read_frame():
    cam = open_camera()
    ok, frame = cam.read()
    if not ok or frame is None:
        close_camera()  # the next call will try to reopen it
        raise VisionError("CAMERA_READ_FAILED")
    return frame


def crop_frame(frame):
    """Cut out the tray area chosen with --setup-crop. No crop set = whole frame."""
    crop = get_config().get("crop")
    if not crop:
        return frame
    x, y, w, h = [int(v) for v in crop]
    height, width = frame.shape[:2]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = min(w, width - x)
    h = min(h, height - y)
    if w < 10 or h < 10:
        raise VisionError("CROP_INVALID (run: python vision.py --setup-crop)")
    return frame[y:y + h, x:x + w]


def capture_stable_image():
    """Wait until several frames in a row look the same (item has stopped moving)."""
    cfg = get_config()
    if cfg["use_mock_camera"]:
        return np.full((300, 300, 3), 200, dtype=np.uint8)  # plain grey test image

    for _ in range(int(cfg["warmup_frames"])):  # throw away old buffered frames
        read_frame()

    previous = None
    stable_count = 0
    deadline = time.time() + float(cfg["stable_timeout_s"])
    while time.time() < deadline:
        frame = crop_frame(read_frame())
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if previous is not None and previous.shape == gray.shape:
            difference = float(np.mean(cv2.absdiff(gray, previous)))
            if difference < float(cfg["stable_diff_threshold"]):
                stable_count += 1
                if stable_count >= int(cfg["stable_frames_needed"]):
                    if float(np.mean(gray)) < float(cfg["min_brightness"]):
                        raise VisionError("IMAGE_TOO_DARK (lamp off or camera covered?)")
                    return frame
            else:
                stable_count = 0
        previous = gray
    raise VisionError("IMAGE_NOT_STABLE (item still moving, or lighting flickering)")


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def _interpreter_class():
    """Use whichever TensorFlow Lite / LiteRT runtime is installed."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError:
        raise VisionError("NO_TFLITE_RUNTIME (install the packages in requirements-vision.txt)")


def canonical_label(label):
    label = label.strip().upper()
    return {"METALS": "METAL"}.get(label, label)


def read_labels(path):
    """Accepts 'PLASTIC' or Teachable Machine style '1 PLASTIC' lines."""
    if not os.path.exists(path):
        raise VisionError(f"LABELS_FILE_MISSING ({path})")
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                if int(parts[0]) != len(labels):
                    raise VisionError("LABEL_INDEX_ORDER_INVALID")
                text = parts[1]
            labels.append(canonical_label(text))
    unknown = [label for label in labels if label not in VALID_LABELS]
    if unknown:
        raise VisionError(f"UNKNOWN_LABELS {unknown} (allowed: {VALID_LABELS})")
    if len(labels) != len(VALID_LABELS) or set(labels) != set(VALID_LABELS):
        raise VisionError("LABEL_SET_INVALID (expected five unique labels)")
    return labels


def preprocess(bgr, width, height, dtype=np.float32, quant=(0.0, 0)):
    """Turn a camera image into exactly what the model expects."""
    cfg = get_config()
    img = bgr
    if cfg["resize_mode"] == "center_crop":
        h, w = img.shape[:2]
        side = min(h, w)
        top = (h - side) // 2
        left = (w - side) // 2
        img = img[top:top + side, left:left + side]
    if str(cfg["color_order"]).upper() == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV gives BGR
    # Match AI/ML #1 verification: Pillow RGB stretch resize, bicubic.
    if cfg.get("resize_mode") == "handover_stretch":
        img = np.asarray(Image.fromarray(img).resize((width, height), Image.Resampling.BICUBIC))
    else:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    dtype = np.dtype(dtype)
    if dtype == np.uint8:
        return img[np.newaxis, ...].astype(np.uint8)

    x = img.astype(np.float32)
    norm = cfg["normalization"]
    if norm == "minus1_to_1":
        x = x / 127.5 - 1.0
    elif norm == "zero_to_1":
        x = x / 255.0
    elif norm == "none":
        pass
    else:
        raise VisionError(f"UNKNOWN_NORMALIZATION ({norm})")

    if dtype == np.int8:
        scale, zero = quant
        if not scale:
            raise VisionError("INT8_MODEL_WITHOUT_QUANTIZATION_INFO")
        x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
    else:
        x = x.astype(dtype)
    return x[np.newaxis, ...]


class TFLiteModel:
    def __init__(self, model_path, labels_path):
        if not os.path.exists(model_path):
            raise VisionError(f"MODEL_FILE_MISSING ({model_path})")
        self.labels = read_labels(labels_path)
        Interpreter = _interpreter_class()
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        inputs, outputs = self.interpreter.get_input_details(), self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise VisionError("UNEXPECTED_MODEL_IO")
        self.inp, self.out = inputs[0], outputs[0]

        shape = [int(v) for v in self.inp["shape"]]
        if shape != [1, 224, 224, 3] or np.dtype(self.inp["dtype"]) != np.dtype(np.float32):
            raise VisionError(f"UNEXPECTED_INPUT_SHAPE {shape} (expected [1, H, W, 3])")
        self.height, self.width = shape[1], shape[2]
        if list(self.out["shape"]) != [1, 5] or np.dtype(self.out["dtype"]) != np.dtype(np.float32):
            raise VisionError("UNEXPECTED_OUTPUT_TENSOR")
        n_outputs = int(self.out["shape"][-1])
        if n_outputs != len(self.labels):
            raise VisionError(
                f"LABEL_COUNT_MISMATCH (model gives {n_outputs}, labels.txt has {len(self.labels)})")

    def predict(self, bgr):
        x = preprocess(bgr, self.width, self.height, self.inp["dtype"], self.inp["quantization"])
        self.interpreter.set_tensor(self.inp["index"], x)
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.out["index"])[0].astype(np.float32)
        if np.dtype(self.out["dtype"]) in (np.dtype(np.uint8), np.dtype(np.int8)):
            scale, zero = self.out["quantization"]
            if scale:
                y = (y - zero) * scale
        if not np.isfinite(y).all() or y.shape != (5,):
            raise VisionError("INVALID_MODEL_OUTPUT")
        if y.min() < 0 or abs(float(y.sum()) - 1.0) > 0.05:  # raw scores -> probabilities
            e = np.exp(y - y.max())
            y = e / e.sum()
        best = int(np.argmax(y))
        probs = {label: round(float(p), 4) for label, p in zip(self.labels, y)}
        return self.labels[best], float(y[best]), probs


class MockModel:
    """Random answers so Core can build and test before the real model exists."""
    labels = VALID_LABELS

    def predict(self, bgr):
        label = random.choice(VALID_LABELS)
        confidence = round(random.uniform(0.40, 0.99), 4)
        rest = (1.0 - confidence) / (len(VALID_LABELS) - 1)
        probs = {name: (confidence if name == label else round(rest, 4)) for name in VALID_LABELS}
        return label, confidence, probs


def get_model():
    """Load the model once and keep it in memory."""
    global _model
    if _model is not None:
        return _model
    cfg = get_config()
    if cfg["use_mock_model"]:
        _model = MockModel()
    else:
        _model = TFLiteModel(abs_path(cfg["model_path"]), abs_path(cfg["labels_path"]))
    return _model


# ----------------------------------------------------------------------------
# Probe and decision rules (team notebook, page 8)
# ----------------------------------------------------------------------------
def interpret_probe(moisture_raw):
    """Turn the raw analog number into a status using EEE's calibration."""
    probe = get_config()["probe"]
    if moisture_raw is None or moisture_raw == "":
        return PROBE_MISSING
    try:
        value = int(float(moisture_raw))
    except (TypeError, ValueError):
        return PROBE_INVALID
    if value < int(probe["valid_min"]) or value > int(probe["valid_max"]):
        return PROBE_INVALID
    threshold = int(probe["conductive_threshold"])
    conductive = value <= threshold if probe["wet_reading_is_low"] else value >= threshold
    return PROBE_CONDUCTIVE if conductive else PROBE_NOT_CONDUCTIVE


def decide(label, confidence, probe_status):
    """Return (destination, reason). Rules are checked in the notebook's order."""
    cfg = get_config()
    threshold = float(cfg["confidence_threshold"])
    rule_on = bool(cfg["probe"]["contamination_rule_enabled"])

    # Rule 1: unknown, OTHER or low confidence -> REJECT
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        return REJECT, "Invalid confidence"
    if label not in VALID_LABELS:
        return REJECT, f"Unknown label '{label}'"
    if label == "OTHER":
        return REJECT, f"Predicted OTHER (unfamiliar object), confidence {confidence:.2f}"
    if confidence < threshold:
        return REJECT, f"Low confidence: {label} {confidence:.2f} < threshold {threshold:.2f}"

    probe_note = {
        PROBE_MISSING: "no probe reading received",
        PROBE_INVALID: "probe reading out of range",
        PROBE_NOT_CONDUCTIVE: "probe not conductive (dry OR no contact - not proof of dryness)",
        PROBE_CONDUCTIVE: "probe conductive",
    }[probe_status]

    # Rule 2: confident ORGANIC -> WET (note disagreement)
    if label == "ORGANIC":
        reason = f"Confident ORGANIC {confidence:.2f}"
        if probe_status == PROBE_NOT_CONDUCTIVE:
            reason += "; SENSOR DISAGREEMENT logged: " + probe_note
        else:
            reason += "; " + probe_note
        return "WET", reason

    # Rule 3: confident METAL -> METAL (high conductivity is normal for metal)
    if label == "METAL":
        return "METAL", f"Confident METAL {confidence:.2f}; {probe_note} (not used to reject metal)"

    # Rules 4 and 5: confident PLASTIC or PAPER
    destination = LABEL_TO_DESTINATION[label]
    if probe_status == PROBE_CONDUCTIVE:
        if rule_on:
            return REJECT, f"Confident {label} {confidence:.2f} but probe conductive: possible wet contamination"
        return destination, (f"Confident {label} {confidence:.2f}; probe conductive but contamination "
                             f"rule disabled until EEE calibration is verified")
    return destination, f"Confident {label} {confidence:.2f}; {probe_note}"


# ----------------------------------------------------------------------------
# The function Core calls
# ----------------------------------------------------------------------------
def classify(moisture_raw=None):
    start = time.perf_counter()
    cfg = get_config()
    result = {
        "label": "NONE",
        "confidence": 0.0,
        "destination": REJECT,
        "reason": "",
        "ok": False,
        "probe_status": interpret_probe(moisture_raw),
        "moisture_raw": moisture_raw,
        "mock": bool(cfg["use_mock_model"] or cfg["use_mock_camera"]),
        "probabilities": {},
        "image_path": "",
        "vision_ms": 0,
    }
    image = None
    try:
        image = capture_stable_image()
        model = get_model()
        if isinstance(model, MockModel):
            result["mock"] = True
        label, confidence, probs = model.predict(image)
        result.update(label=label, confidence=round(confidence, 4), probabilities=probs, ok=True)
        destination, reason = decide(label, confidence, result["probe_status"])
    except VisionError as e:
        destination, reason = REJECT, f"Vision failure: {e}"
    except Exception as e:  # never let an unexpected error crash Core's loop
        close_camera()
        destination, reason = REJECT, f"Vision failure: unexpected {type(e).__name__}: {e}"

    if result["mock"]:
        reason = "MOCK MODEL (not real) - " + reason
    result["destination"] = destination
    result["reason"] = reason
    result["vision_ms"] = int((time.perf_counter() - start) * 1000)
    try:
        _save_and_log(image, result)
    except Exception as e:
        print(f"[vision] warning: could not save log/capture: {e}", file=sys.stderr)
    return result


LOG_COLUMNS = ["timestamp", "label", "confidence", "destination", "ok", "mock", "probe_status",
               "moisture_raw", "vision_ms", "image_path", "reason"]


def _save_and_log(image, result):
    cfg = get_config()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    if cfg["save_captures"] and image is not None:
        folder = abs_path(cfg["captures_folder"])
        os.makedirs(folder, exist_ok=True)
        name = f"{stamp}_{result['label']}_{result['confidence']:.2f}_{result['destination']}.jpg"
        path = os.path.join(folder, name)
        if imwrite_any(path, image):
            result["image_path"] = path
    log_path = abs_path(cfg["log_file"])
    is_new = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([stamp] + [result[c] for c in LOG_COLUMNS[1:]])


# ----------------------------------------------------------------------------
# Command-line tools
# ----------------------------------------------------------------------------
def list_cameras(max_index=5):
    print("Checking camera numbers 0 to", max_index - 1, "...")
    found = False
    for i in range(max_index):
        cap = _open_capture(i)
        ok, frame = (cap.read() if cap.isOpened() else (False, None))
        if ok and frame is not None:
            found = True
            snap = os.path.join(HERE, f"camera_test_{i}.jpg")
            imwrite_any(snap, frame)
            print(f"  camera {i}: WORKS  {frame.shape[1]}x{frame.shape[0]}  -> snapshot saved as {snap}")
        else:
            print(f"  camera {i}: not available")
        cap.release()
    if found:
        print("Open the camera_test_N.jpg files, find the tray camera, and put that N as "
              "\"camera_index\" in vision_config.json.")
    else:
        print("No camera found. Check the cable / phone webcam app and close other apps using the camera.")


def setup_crop():
    print("A window will open. Arrange the tray, lamp and white background exactly as in the demo.")
    print("Press SPACE to freeze the picture, or Q to cancel.")
    window = "Camera - SPACE = freeze, Q = cancel"
    frame = None
    try:
        while True:
            frame = read_frame()
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                break
            if key in (ord("q"), ord("Q")):
                print("Cancelled.")
                return
        cv2.destroyAllWindows()
        print("Drag a box around the tray area only, then press ENTER. Press C to cancel.")
        x, y, w, h = [int(v) for v in cv2.selectROI("Select tray area, then ENTER", frame, True)]
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            print("No box drawn. Crop not changed.")
            return
        update_config_file("crop", [x, y, w, h])
        print(f"Saved crop [x={x}, y={y}, w={w}, h={h}] into vision_config.json")
    finally:
        close_camera()
        cv2.destroyAllWindows()


def run_preview():
    model = None
    try:
        model = get_model()
    except Exception as e:
        print(f"Model not loaded ({e}). Showing camera only.")
    print("Press Q in the window to quit.")
    errors = 0
    try:
        while True:
            try:
                frame = crop_frame(read_frame())
                errors = 0
            except VisionError as e:
                errors += 1
                print("Camera error:", e)
                if errors >= 5:
                    print("Too many camera errors, stopping.")
                    break
                time.sleep(1)
                continue
            show = frame.copy()
            if model is not None:
                label, confidence, _ = model.predict(frame)
                destination, _ = decide(label, confidence, PROBE_MISSING)
                text = f"{label} {confidence:.2f} -> {destination}"
                if isinstance(model, MockModel):
                    text = "MOCK " + text
                cv2.putText(show, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Tray preview (Q = quit)", show)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        close_camera()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Vision module for the Smart Waste Segregator")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list-cameras", action="store_true", help="find working camera numbers")
    group.add_argument("--setup-crop", action="store_true", help="select the tray area")
    group.add_argument("--preview", action="store_true", help="live camera + prediction window")
    group.add_argument("--once", nargs="?", const="", metavar="MOISTURE_RAW",
                       help="run classify() once, optionally with a probe value")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
    elif args.setup_crop:
        setup_crop()
    elif args.preview:
        run_preview()
    elif args.once is not None:
        value = None if args.once == "" else args.once
        result = classify(value)
        close_camera()
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
