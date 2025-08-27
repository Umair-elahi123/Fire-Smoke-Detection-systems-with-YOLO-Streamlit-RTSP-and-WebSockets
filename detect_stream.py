import cv2
import time
import torch
from ultralytics import YOLO
from turbojpeg import TurboJPEG

jpeg = TurboJPEG()

# 🔹 Custom drawer for bounding boxes + FPS
# 🔹 One merged bounding box per class (FIRE & SMOKE separately)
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

    # ✅ Check for empty detections
    if results.boxes is None or len(results.boxes) == 0:
        return frame   # nothing detected → return unchanged frame

    # Collect bounding boxes per class
    for box in results.boxes:
        cls_id = int(box.cls.cpu().numpy())
        conf = float(box.conf.cpu().numpy())
        label = results.names[cls_id].upper()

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

    # Draw one box per class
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


# 🔹 Detect from video file
def detect_stream(input_path, output_path, sample_rate=3):
    """
    Detect fire/smoke in a video file using YOLO and TurboJPEG.
    Keeps output video the same length as input.
    Avoids blinking by reusing last detections.
    """
    model = YOLO('/home/intern-2/fire_smoke_detection/models/75 best.pt')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        yield None, "❌ Cannot open video."
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS) or 25)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    last_time = time.time()

    # 🔹 Keep last results to reuse on skipped frames
    last_results = None
    fps_now = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # Run YOLO only every Nth frame
        if frame_count % sample_rate == 0:
            results = model.predict(frame, conf=0.25, device=device, verbose=False)[0]
            last_results = results

            # FPS calculation
            curr_time = time.time()
            fps_now = 1 / max(curr_time - last_time, 1e-6)
            last_time = curr_time

        # 🔹 Always draw using last_results (so boxes persist)
        if last_results is not None:
            annotated = draw_class_boxes(frame.copy(), last_results, fps=fps_now)
        else:
            annotated = frame.copy()

        # Write to output video
        out.write(annotated)

        # Encode with TurboJPEG for Streamlit
        frame_bytes = jpeg.encode(annotated)
        progress = int((frame_count / total_frames) * 100)
        yield frame_bytes, f"{progress}% done"

    cap.release()
    out.release()
    yield None, "✅ Detection complete"
