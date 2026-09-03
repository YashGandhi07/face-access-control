# YOLOv8-face weights

`yolo_detector.py` needs a face-finetuned YOLOv8 checkpoint (base YOLOv8 is
trained on COCO classes, not faces). Not bundled here -- place one at
`models/yolov8n-face.pt` (path configurable via `Settings.model_dir`), e.g.
from a community face-finetuned release such as akanametov/yolov8-face.

`benchmark.py` skips the YOLO side with a clear message if the weights file
is missing, rather than failing the whole script.
