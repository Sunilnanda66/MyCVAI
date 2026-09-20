# Room Vision Console — Chrome / Localhost

Converted from the supplied Tkinter application into a Chrome web app while keeping the core behavior: webcam preview, YOLOv8 detection, bounding boxes, confidence labels, enter/leave tracking, event log, voice on/off, room description, and clear log. The browser sends frames only to the local Flask server at 127.0.0.1.

## Windows
1. Install Python 3.10+.
2. Open Command Prompt in this folder.
3. `python -m venv .venv`
4. `.venv\\Scripts\\activate`
5. `pip install -r requirements.txt`
6. `python app.py`
7. Open Chrome at `http://127.0.0.1:5000`

The first run downloads `yolov8n.pt` automatically. Chrome asks for camera permission; choose Allow. Voice uses the browser's local Speech Synthesis API, so pyttsx3 is no longer required.
