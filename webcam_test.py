"""Webcam-only face verification test. No gate controls are connected."""
import time
import cv2
import numpy as np
import watch

detector = cv2.FaceDetectorYN.create(str(watch.DETECTOR), "", (320, 320), .85)
recognizer = cv2.FaceRecognizerSF.create(str(watch.RECOGNIZER), "")
references = []
for path in sorted(watch.REFERENCE.rglob('*')):
    if not path.is_file() or path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        continue
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        continue
    scale = min(1.0, 1024 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = watch.faces_in(image, detector)
    if len(faces) == 1:
        name = path.relative_to(watch.REFERENCE).parts[0] if path.parent != watch.REFERENCE else 'Unnamed person'
        references.append((name, recognizer.feature(recognizer.alignCrop(image, faces[0]))))
if not references:
    raise SystemExit('No usable reference photos found.')
camera_index = 0
camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
if not camera.isOpened():
    raise SystemExit('Could not open the PC camera. Check camera permissions and other apps.')
last_check = 0
label = 'Looking for a face...'
streak, previous_name = 0, None
try:
    while True:
        ok, frame = camera.read()
        if not ok:
            print('Camera stopped providing frames.')
            break
        if time.monotonic() - last_check >= 0.5:
            last_check = time.monotonic()
            faces = watch.faces_in(frame, detector)
            if len(faces) != 1:
                label = f'No decision - {len(faces)} faces detected'
                streak, previous_name = 0, None
            else:
                feature = recognizer.feature(recognizer.alignCrop(frame, faces[0]))
                score, name = max((recognizer.match(ref, feature, cv2.FaceRecognizerSF_FR_COSINE), name) for name, ref in references)
                if score >= .50:
                    streak = streak + 1 if name == previous_name else 1
                    previous_name = name
                else:
                    streak, previous_name = 0, None
                label = f'Possible match: {name} ({score:.2f})' if streak >= 3 else f'No confirmed match ({score:.2f})'
        cv2.putText(frame, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 255), 2)
        cv2.putText(frame, f'Camera {camera_index} - C: switch camera  Q: quit', (15, 65), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        cv2.imshow('Hik face verification - webcam test', frame)
        key = cv2.waitKey(1) & 0xff
        if key in (ord('q'), 27):
            break
        if key == ord('c'):
            camera.release()
            camera_index = 1 - camera_index
            camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not camera.isOpened():
                print(f'Camera {camera_index} unavailable; returning to the other camera.')
                camera.release()
                camera_index = 1 - camera_index
                camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if not camera.isOpened():
                    print('Could not reopen camera.')
                    break
            streak, previous_name = 0, None
        if cv2.getWindowProperty('Hik face verification - webcam test', cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
