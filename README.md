# Gesture Identification (MediaPipe + OpenCV)

A webcam project to understand the computer vision flow behind gesture identification:
camera frame -> MediaPipe hand landmarks (21 points) -> rules -> a gesture name (static mode)
or a mouse action (dynamic mode).

## Run it again (Windows, Python 3.12)

Clone into a folder that is NOT inside OneDrive (for example `C:\projects`), so the project and its
virtual environment do not use cloud storage again.

```powershell
cd C:\projects
git clone https://github.com/sreesaipravallika/gesture_identification_static_and_dynamic.git
cd gesture_identification_static_and_dynamic
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python air_control.py
```

In VS Code: open the folder, then choose the interpreter `venv\Scripts\python.exe`
(Ctrl+Shift+P, "Python: Select Interpreter", "Enter interpreter path").

The first run downloads two model files (`hand_landmarker.task` and `gesture_recognizer.task`) from
Google's storage, so you need internet once. They are not stored in this repository.

## Controls

The program starts in static mode: it names your hand pose and never touches the mouse.

| Key | Effect |
| --- | --- |
| `s` | Static mode (names the pose) |
| `d` | Dynamic mode (cursor, click, drag, scroll, swipe) |
| `[` / `]` | Smoother cursor / faster cursor |
| `p` | Pause or resume dynamic control |
| `q` | Quit |

## Files

- `air_control.py` - the main script (static and dynamic modes)
- `stage1_pretrained.py` - Stage 1: Google's pretrained recognizer for 7 gestures
- `requirements.txt` - exact library versions, created with `pip freeze`