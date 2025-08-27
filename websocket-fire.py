# websocket-fire.py
import asyncio
import json
import cv2
import base64
import time
import torch
from fastapi import FastAPI, WebSocket, Body, Query
from ultralytics import YOLO

app = FastAPI()

# ---------------- YOLO model ----------------
model = YOLO('/home/intern-2/fire_smoke_detection/models/75 best.pt')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# ---------------- RTSP streams ----------------
streams = {}  # Dict[str, str]


@app.post("/add_source")
async def add_source(data: dict = Body(...)):
    """Add RTSP stream."""
    rtsp_url = data.get("rtsp_url")
    if not rtsp_url:
        return {"error": "rtsp_url is required"}

    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        return {"error": f"Cannot open RTSP stream: {rtsp_url}"}

    streams[rtsp_url] = rtsp_url
    cap.release()
    return {"message": f"RTSP source added: {rtsp_url}"}


def open_stream(rtsp_url):
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return cap


# ---------------- Drawing function ----------------
def draw_class_boxes(frame, results, fps=None):
    colors = {"SMOKE": (255, 0, 0), "FIRE": (0, 0, 255)}
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    overlay = frame.copy()
    class_boxes = {}

    if results.boxes is None or len(results.boxes) == 0:
        return frame

    for box in results.boxes:
        cls_id = int(box.cls.cpu().numpy())
        conf = float(box.conf.cpu().numpy())
        label = results.names[cls_id].upper()
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

        if label not in class_boxes:
            class_boxes[label] = {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2, "conf": conf}
        else:
            class_boxes[label]["x_min"] = min(class_boxes[label]["x_min"], x1)
            class_boxes[label]["y_min"] = min(class_boxes[label]["y_min"], y1)
            class_boxes[label]["x_max"] = max(class_boxes[label]["x_max"], x2)
            class_boxes[label]["y_max"] = max(class_boxes[label]["y_max"], y2)
            class_boxes[label]["conf"] = max(class_boxes[label]["conf"], conf)

    for label, info in class_boxes.items():
        color = colors.get(label, (255, 255, 255))
        conf = info["conf"] * 100
        text = f"{label} {conf:.1f}%"
        x1, y1, x2, y2 = info["x_min"], info["y_min"], info["x_max"], info["y_max"]

        alpha = 0.25
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1), (x1 + tw + 6, y1 + th + 8), color, -1)
        cv2.putText(frame, text, (x1 + 3, y1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return frame


# ---------------- WebSocket endpoint ----------------
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, rtsp_url: str = Query(None)):
    await websocket.accept()

    if rtsp_url:
        url = streams.get(rtsp_url)
        if not url:
            await websocket.send_text(json.dumps({"error": f"No such RTSP source: {rtsp_url}"}))
            await websocket.close()
            return
    else:
        if not streams:
            await websocket.send_text(json.dumps({"error": "No RTSP source defined"}))
            await websocket.close()
            return
        url = next(iter(streams.values()))

    cap = open_stream(url)
    frame_count = 0
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.release()
                await asyncio.sleep(2)
                cap = open_stream(url)
                continue

            frame_count += 1
            frame = cv2.resize(frame, (640, 480))
            results = model.predict(frame, conf=0.25, device=device, verbose=False)[0]

            curr_time = time.time()
            fps_now = 1 / max(curr_time - last_time, 1e-6)
            last_time = curr_time

            annotated = draw_class_boxes(frame.copy(), results, fps=fps_now)

            # Encode frame to base64 using OpenCV
            success, buffer = cv2.imencode(".jpg", annotated)
            if not success:
                continue
            frame_b64 = base64.b64encode(buffer).decode("utf-8")

            # Send via WebSocket
            payload = {"frame": frame_b64, "frame_count": frame_count}
            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.05)

    except Exception as e:
        print("WebSocket error:", e)
    finally:
        cap.release()
        await websocket.close()


# ---------------- Run server ----------------
if __name__ == "__main__":
    import uvicorn
    print("🚀 Fire/Smoke WebSocket server running on port 9000...")
    uvicorn.run(app, host="0.0.0.0", port=9000)
