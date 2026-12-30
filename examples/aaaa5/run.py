from pathlib import Path

import cv2
from thervideo import TherVideoPipeline
from thervideo.video import to_model_frame

from aaaa5 import AAAA5

weights = Path("/path/to/thervideo/checkpoints")
video_path = "/path/to/input.mp4"
output = Path("thermal_frames")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise OSError(f"无法打开视频：{video_path}")

pipe = TherVideoPipeline.from_pretrained(
    str(weights / "Wan2.2-TI2V-5B-Diffusers"),
    str(weights / "thervideo_offline.safetensors"),
)
stream = AAAA5(pipe)
output.mkdir(exist_ok=True)

i = 0
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    rgb = to_model_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    thermal = stream.predict(rgb)
    cv2.imwrite(str(output / f"{i:06d}.png"), thermal)
    i += 1

cap.release()
