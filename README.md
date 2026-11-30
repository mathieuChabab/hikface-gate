# HikFace

Windows prototype for detecting Hik-Connect call controls and comparing a face locally. Requires OpenCV YuNet and SFace ONNX models in `models/` and reference photos under `reference/<person>/`. Reference photos, recordings, model files, and logs are excluded.

**Status:** The current script attempts both unlock controls for either entrance. It does not distinguish entrances or detect presentation attacks. Button matching and face verification require further live testing. A matching face can trigger physical gate controls when `watch.py` is running.

Install Python packages with `pip install -r requirements.txt`. Obtain the models from the OpenCV Zoo YuNet and SFace directories, saving them as `models/yunet.onnx` and `models/sface.onnx` respectively. Run `python watch.py` with Hik-Connect on the primary screen or `python webcam_test.py` to test a webcam.
