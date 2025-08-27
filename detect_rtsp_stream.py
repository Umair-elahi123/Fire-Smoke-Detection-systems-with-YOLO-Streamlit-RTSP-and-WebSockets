import cv2
import time
import torch
from ultralytics import YOLO
from turbojpeg import TurboJPEG

jpeg = TurboJPEG()

# 🔹 Drawer for separate FIRE & SMOKE boxes (one label each with max confidence)
def draw_class_boxes(frame, results, fps=None):
    # Define colors (BGR)
    colors = {
        "SMOKE": (255, 0, 0),   # Blue
        "FIRE": (0, 0, 255)     # Red
    }

    # FPS in green (top-left corner)
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    overlay = frame.copy()
    class_boxes = {}

    # Collect bounding boxes per class
    for box in results[0].boxes:
        cls_id = int(box.cls.cpu().numpy())
        conf = float(box.conf.cpu().numpy())
        label = results[0].names[cls_id].upper()

        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

        if label not in class_boxes:
            class_boxes[label] = {
                "x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2,
                "conf": conf
            }
        else:
            # Expand box to cover all detections of same class
            class_boxes[label]["x_min"] = min(class_boxes[label]["x_min"], x1)
            class_boxes[label]["y_min"] = min(class_boxes[label]["y_min"], y1)
            class_boxes[label]["x_max"] = max(class_boxes[label]["x_max"], x2)
            class_boxes[label]["y_max"] = max(class_boxes[label]["y_max"], y2)
            class_boxes[label]["conf"] = max(class_boxes[label]["conf"], conf)  # keep highest conf

    # Draw separate boxes per class
    for label, info in class_boxes.items():
        color = colors.get(label, (255, 255, 255))
        conf = info["conf"] * 100
        text = f"{label} {conf:.1f}%"

        x1, y1, x2, y2 = info["x_min"], info["y_min"], info["x_max"], info["y_max"]

        # Transparent shaded box
        alpha = 0.25
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Text background
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1), (x1 + tw + 6, y1 + th + 8), color, -1)

        # Label text (smaller font)
        cv2.putText(frame, text, (x1 + 3, y1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame


# 🔹 Detect from RTSP stream
def detect_rtsp(rtsp_url, skip_frames=2):
    """
    Detect fire/smoke from an RTSP stream using YOLO and TurboJPEG.
    Yields JPEG bytes for Streamlit and FPS info.
    """
    model = YOLO('/home/intern-2/fire_smoke_detection/models/75 best.pt')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        yield None, "❌ Failed to open RTSP stream."
        return

    frame_count = 0
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            yield None, "⚠️ Stream disconnected or no frame received."
            time.sleep(1)
            continue

        frame_count += 1
        if frame_count % skip_frames != 0:
            continue

        frame = cv2.resize(frame, (640, 480))

        # YOLO inference
        results = model.predict(frame, conf=0.25, device=device, verbose=False)

        # FPS calculation
        curr_time = time.time()
        fps_now = 1 / max(curr_time - last_time, 1e-6)
        last_time = curr_time

        # 🔹 Draw separate class bounding boxes
        annotated = draw_class_boxes(frame, results, fps=fps_now)

        # Encode with TurboJPEG
        frame_bytes = jpeg.encode(annotated)
        yield frame_bytes, f"📡 Frame {frame_count} | FPS: {fps_now:.2f}"

    cap.release()
