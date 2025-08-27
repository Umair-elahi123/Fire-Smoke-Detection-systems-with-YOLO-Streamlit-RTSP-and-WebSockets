# app.py
import utils.http_session
import utils.transport
import utils.session
import streamlit as st
from pathlib import Path
import time
from detect_stream import detect_stream
from detect_rtsp_stream import detect_rtsp

# Create folders
Path("inputs").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

uploaded_video_path = "inputs/uploaded_video.mp4"
output_path = "outputs/output_video.mp4"

# Streamlit page setup
st.set_page_config(page_title="🔥 Fire & Smoke Detection", layout="wide")

# ===== Custom CSS for Professional Dark UI with smaller buttons =====
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #1a1a1a, #0d0d0d); color: #f5f5f5; font-family: 'Segoe UI', sans-serif; }
    h1, h2, h3, h4 { color: #ffae00 !important; text-align: center; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { display: flex; justify-content: center; gap: 25px; border-bottom: none !important; margin: 20px 0; }
    .stTabs [data-baseweb="tab"] { background: #262626; color: #f5f5f5; font-size: 18px; font-weight: 600; padding: 15px 35px; border-radius: 14px; border: 2px solid #ffae00; transition: all 0.3s ease-in-out; box-shadow: 0px 4px 10px rgba(0,0,0,0.5); }
    .stTabs [aria-selected="true"] { background: linear-gradient(45deg, #ff6600, #ffaa00); color: black !important; font-weight: 700; border: 2px solid #ffaa00; transform: scale(1.05); }

    /* Smaller Buttons */
    .stButton>button {
        background: linear-gradient(45deg, #ff6600, #ffaa00);
        color: black;
        font-size: 14px;
        font-weight: 600;
        padding: 8px 20px;
        border-radius: 10px;
        border: none;
        box-shadow: 0px 3px 8px rgba(0,0,0,0.5);
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(45deg, #ffaa00, #ff6600);
        color: white;
        transform: scale(1.05);
    }

    .stFileUploader { background-color: #1f1f1f; border: 2px dashed #ffaa00; border-radius: 12px; padding: 20px; }
    .stAlert { border-radius: 10px; padding: 15px; font-weight: 500; }
    .stVideo, .stImage { border-radius: 12px; box-shadow: 0px 4px 15px rgba(0,0,0,0.8); background-color: #1a1a1a; padding: 10px; }
    .stTextInput>div>div>input, .stTextArea textarea { background-color: #262626; color: #f5f5f5; border-radius: 8px; border: 1px solid #444; }
    </style>
""", unsafe_allow_html=True)

# ===== HEADER =====
st.markdown("<h1>🔥 Real-Time Fire & Smoke Detection Dashboard</h1>", unsafe_allow_html=True)
st.markdown("---")

# ==== Tabs ====
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload & Detect Video",
    "📡 CCTV Live Stream (RTSP)",
    "💾 Saved Detections",
    "🌐 Merged WebSocket Detection",
    "💬 Feedback & Help"
])

# ==== TAB 1: Upload Video ====
with tab1:
    st.subheader("📤 Upload a video for fire/smoke detection")
    uploaded_file = st.file_uploader("🎥 Choose a video", type=["mp4"])

    if uploaded_file:
        with open(uploaded_video_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success("✅ Video uploaded successfully!")
        st.video(uploaded_video_path)

    if st.button("🚀 Start Detection", key="video_process"):
        if not uploaded_file:
            st.warning("⚠️ Please upload a video first.")
        else:
            progress_text = st.empty()
            st.info("⏳ Detecting fire/smoke... Please wait...")

            for frame_bytes, prog in detect_stream(uploaded_video_path, output_path):
                if frame_bytes is None:
                    continue
                progress_text.markdown(f"**Progress:** {prog}")

            st.success("✅ Detection completed!")

    if Path(output_path).exists():
        with open(output_path, "rb") as f:
            video_data = f.read()
        st.download_button(
            "📥 Download Processed Video",
            data=video_data,
            file_name="fire_smoke_detected.mp4",
            mime="video/mp4"
        )

# ==== TAB 2: RTSP Stream ====
with tab2:
    st.subheader("📡 RTSP Fire/Smoke Detection")
    rtsp_url = st.text_input("🔗 RTSP Stream URL", value="rtsp://127.0.0.1:8555/fire")
    start_rtsp = st.checkbox("▶️ Start RTSP Stream Detection")

    if start_rtsp and rtsp_url:
        stframe = st.empty()
        progress_text = st.empty()
        st.info("📡 RTSP Stream Detection Running...")

        for frame_bytes, info in detect_rtsp(rtsp_url):
            if frame_bytes is None:
                st.error(info)
                break
            stframe.image(frame_bytes)
            progress_text.markdown(f"**{info}**")

        st.success("✅ RTSP Stream Ended")

# ==== TAB 3: Saved Detections ====
with tab3:
    st.subheader("💾 Saved Detections")
    files = sorted(Path("outputs").glob("*.mp4"), key=lambda f: f.stat().st_mtime, reverse=True)
    if files:
        for file in files:
            st.markdown(f"📹 **{file.name}**")
            st.video(str(file))
            with open(file, "rb") as f:
                st.download_button("⬇️ Download", data=f.read(), file_name=file.name, mime="video/mp4")
            st.markdown("---")
    else:
        st.info("📭 No saved detections found.")

# ==== TAB 4: Merged WebSocket Detection ====
with tab4:
    st.subheader("🌐 Real-time Merged Detection (Lane + Fire/Smoke)")
    st.markdown("Provide WebSocket URLs for lane detection and fire/smoke detection. The results will be merged into a single video stream.")

    detection_type = st.radio(
        "Select Detection Type",
        ["Lane Detection Only", "Fire & Smoke Detection Only", "Both"],
        index=0
    )

    lane_ws_url = st.text_input("🔗 Lane Detection WebSocket URL", placeholder="ws://192.168.0.141:8000/ws")
    fire_ws_url = ""
    if detection_type in ["Fire & Smoke Detection Only", "Both"]:
        fire_ws_url = st.text_input("🔗 Fire/Smoke Detection WebSocket URL", placeholder="ws://192.168.0.141:9000/ws")

    if st.button("🚀 Start Merged WebSocket Detection"):
        if detection_type == "Lane Detection Only" and not lane_ws_url:
            st.warning("⚠️ Please provide the Lane Detection WebSocket URL.")
        elif detection_type == "Fire & Smoke Detection Only" and not fire_ws_url:
            st.warning("⚠️ Please provide the Fire/Smoke Detection WebSocket URL.")
        elif detection_type == "Both" and (not lane_ws_url or not fire_ws_url):
            st.warning("⚠️ Please provide both WebSocket URLs.")
        else:
            stframe = st.empty()
            status_text = st.empty()

            import asyncio, websockets, json, cv2, numpy as np, base64
            from collections import deque

            # 🔹 Queues to buffer frames until both streams start
            frame_buffers = {"lane": deque(maxlen=60), "fire": deque(maxlen=60)}

            async def receive_frame(url, key):
                try:
                    async with websockets.connect(url, max_size=None) as ws:
                        while True:
                            msg = await ws.recv()
                            data = json.loads(msg)
                            if "frame" in data:
                                frame_bytes = base64.b64decode(data["frame"])
                                frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
                                frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
                                if frame is not None:
                                    frame_buffers[key].append(frame)  # 🔹 Store in buffer
                            elif "info" in data:
                                status_text.markdown(f"**{key}:** {data['info']}")
                except Exception as e:
                    status_text.warning(f"{key} connection ended: {e}")

            async def display_merged():
                started = False
                while True:
                    # Wait until both have at least 1 frame if running "Both"
                    if detection_type == "Both":
                        if len(frame_buffers["lane"]) > 0 and len(frame_buffers["fire"]) > 0:
                            started = True
                        if not started:
                            await asyncio.sleep(0.01)
                            continue

                        lane_frame = frame_buffers["lane"].popleft()
                        fire_frame = frame_buffers["fire"].popleft()

                        # Resize fire frame if needed
                        if lane_frame.shape != fire_frame.shape:
                            fire_frame = cv2.resize(fire_frame, (lane_frame.shape[1], lane_frame.shape[0]))

                        merged = cv2.addWeighted(lane_frame, 0.7, fire_frame, 0.3, 0)
                        stframe.image(merged, channels="BGR", caption="Merged Detection")

                    elif detection_type == "Lane Detection Only":
                        if len(frame_buffers["lane"]) > 0:
                            frame = frame_buffers["lane"].popleft()
                            stframe.image(frame, channels="BGR", caption="Lane Detection")

                    elif detection_type == "Fire & Smoke Detection Only":
                        if len(frame_buffers["fire"]) > 0:
                            frame = frame_buffers["fire"].popleft()
                            stframe.image(frame, channels="BGR", caption="Fire/Smoke Detection")

                    await asyncio.sleep(0.03)

            async def main():
                tasks = []
                if detection_type in ["Lane Detection Only", "Both"]:
                    tasks.append(receive_frame(lane_ws_url, "lane"))
                if detection_type in ["Fire & Smoke Detection Only", "Both"]:
                    tasks.append(receive_frame(fire_ws_url, "fire"))
                tasks.append(display_merged())
                await asyncio.gather(*tasks)

            asyncio.run(main())


# ==== TAB 5: Feedback ====
with tab5:
    st.subheader("💬 Share Your Feedback")
    feedback = st.text_area("📝 Your feedback")
    contact = st.text_input("📧 Your email (optional)")

    if st.button("📨 Submit Feedback"):
        with open("feedback.txt", "a") as f:
            f.write(f"Feedback: {feedback}\nEmail: {contact or 'N/A'}\n---\n")
        st.success("🙏 Thanks for your feedback!")
