"""Local, observation-only Hik-Connect call and face verification prototype."""
import time
import ctypes
from pathlib import Path

import cv2
import mss
import numpy as np

ROOT = Path(__file__).resolve().parent
DETECTOR = ROOT / "models" / "yunet.onnx"
RECOGNIZER = ROOT / "models" / "sface.onnx"
REFERENCE = ROOT / "reference"
MATCH_THRESHOLD = 0.65


def faces_in(image, detector):
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    return [] if faces is None else list(faces)


def call_controls_visible(image):
    """Look for the recorded red, two blue, and green circular call controls."""
    h, w = image.shape[:2]
    region = image[int(h * .68):int(h * .93), int(w * .20):int(w * .80)]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    bands = [((0, 120, 120), (10, 255, 255)),
             ((95, 65, 120), (130, 255, 255)),
             ((35, 80, 100), (90, 255, 255))]
    counts = []
    for low, high in bands:
        mask = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circles = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area > w * h * .001 and perimeter and 4 * np.pi * area / perimeter ** 2 > .55:
                circles += 1
        counts.append(circles)
    return counts[0] >= 1 and counts[1] >= 2 and counts[2] >= 1


def unlock_centers(image):
    """Locate the two blue call controls in the previously observed full-screen layout."""
    h, w = image.shape[:2]
    if (w, h) != (1920, 1080) or not call_controls_visible(image):
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((95, 65, 120), np.uint8), np.array((130, 255, 255), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    buttons = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if not perimeter or area < w*h*.001 or 4*np.pi*area/perimeter**2 <= .55:
            continue
        moments = cv2.moments(contour)
        if not moments['m00']:
            continue
        x, y = int(moments['m10']/moments['m00']), int(moments['m01']/moments['m00'])
        if .20*w < x < .80*w and .68*h < y < .93*h:
            buttons.append((x, y))
    return sorted(buttons) if len(buttons) == 2 else []


def hangup_center(image):
    """Find a single red call control in the observed full-screen call layout."""
    h, w = image.shape[:2]
    if (w, h) != (1920, 1080) or not call_controls_visible(image):
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 120, 120), np.uint8), np.array((10, 255, 255), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    buttons = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if not perimeter or area < w*h*.001 or 4*np.pi*area/perimeter**2 <= .55:
            continue
        moments = cv2.moments(contour)
        if not moments['m00']:
            continue
        x, y = int(moments['m10']/moments['m00']), int(moments['m01']/moments['m00'])
        if .40*w < x < .60*w and .68*h < y < .93*h:
            buttons.append((x, y))
    return buttons[0] if len(buttons) == 1 else None


def click_button(x, y):
    user32 = ctypes.windll.user32
    user32.SetCursorPos(x, y)
    user32.mouse_event(2, 0, 0, 0, 0)
    user32.mouse_event(4, 0, 0, 0, 0)


def mask_overlays(image):
    result = image.copy()
    h, w = result.shape[:2]
    # These regions are provisional, based on the recorded 1920x1080 call view.
    result[int(h*.72):int(h*.92), int(w*.25):int(w*.75)] = 0
    result[int(h*.29):int(h*.72), int(w*.87):] = 0
    result[int(h*.76):int(h*.84), int(w*.70):] = 0
    return result


def main():
    for path in (DETECTOR, RECOGNIZER):
        if not path.is_file() or path.stat().st_size < 10000:
            raise SystemExit(f"Missing or incomplete model: {path}")
    detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (320, 320), .85)
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")
    references = []
    for path in sorted(REFERENCE.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Cannot read {path.name}", flush=True)
            continue
        scale = min(1.0, 1024 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found = faces_in(image, detector)
        if len(found) != 1:
            print(f"Skipped {path.name}: expected exactly one detected face, found {len(found)}", flush=True)
            continue
        relative = path.relative_to(REFERENCE)
        name = relative.parts[0] if len(relative.parts) > 1 else "Unnamed person"
        references.append((name, recognizer.feature(recognizer.alignCrop(image, found[0]))))
    if not references:
        raise SystemExit(f"Add clear reference photos containing one face to {REFERENCE} and run again.")
    print(f"Loaded {len(references)} reference image(s). Watching for calls; Ctrl+C stops.", flush=True)
    last_status = None
    consecutive_call = 0
    streak = 0
    streak_name = None
    unlocked = False
    absent_frames = 0
    with mss.mss() as capture:
        while True:
            frame = np.array(capture.grab(capture.monitors[1]))[:, :, :3]
            consecutive_call = consecutive_call + 1 if call_controls_visible(frame) else 0
            if consecutive_call < 2:
                status = "Waiting for incoming call"
                streak = 0
                streak_name = None
                absent_frames += 1
                if absent_frames >= 10:
                    unlocked = False
            else:
                absent_frames = 0
                frame = mask_overlays(frame)
                faces = faces_in(frame, detector)
                if len(faces) != 1:
                    streak = 0
                    streak_name = None
                    status = f"Call detected; no decision ({len(faces)} faces detected)"
                else:
                    feature = recognizer.feature(recognizer.alignCrop(frame, faces[0]))
                    score, name = max((recognizer.match(ref, feature, cv2.FaceRecognizerSF_FR_COSINE), name) for name, ref in references)
                    if score > MATCH_THRESHOLD:
                        streak = streak + 1 if name == streak_name else 1
                        streak_name = name
                    else:
                        streak = 0
                        streak_name = None
                    status = f"Call detected; {f'POSSIBLE MATCH: {name}' if streak >= 3 else 'no confirmed match'}; similarity {score * 100:.1f}%"
                    if streak >= 3 and name.casefold() == 'mathieu' and not unlocked:
                        current = np.array(capture.grab(capture.monitors[1]))[:, :, :3]
                        buttons = unlock_centers(current)
                        if len(buttons) == 2:
                            unlocked = True
                            marker = Path.home() / 'AppData/Local/HikHypnos/automated-click.flag'
                            marker.touch()
                            try:
                                click_button(*buttons[0])
                                time.sleep(.5)
                                current = np.array(capture.grab(capture.monitors[1]))[:, :, :3]
                                refreshed = unlock_centers(current)
                                if len(refreshed) == 2:
                                    click_button(*refreshed[1])
                                    status = f"Mathieu match {score:.3f}; both unlock buttons pressed"
                                else:
                                    status = f"Mathieu match {score:.3f}; first button pressed; second not found"
                                time.sleep(.5)
                                current = np.array(capture.grab(capture.monitors[1]))[:, :, :3]
                                hangup = hangup_center(current)
                                if hangup is not None:
                                    click_button(*hangup)
                                    status += "; end-call button pressed"
                                else:
                                    status += "; end-call button not reliably located"
                            finally:
                                marker.unlink(missing_ok=True)
                        else:
                            status = "Mathieu match; unlock buttons not reliably located"
            if status != last_status:
                message = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {status}"
                print(message, flush=True)
                with (ROOT / "progress.log").open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
                last_status = status
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
