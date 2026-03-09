"""
S1_2dPoseDetect - 2D pose estimation from video.
Uses YOLOv8-pose; at most one person per frame (largest bbox).
Input: video_path. Output: video with pose overlay + JSON landmarks in 2d_pose/.
"""

import json
from pathlib import Path
from typing import Optional

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics: pip install ultralytics")

# COCO 17 keypoints skeleton (0-indexed): nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]

# Default pose model (nano for speed)
DEFAULT_MODEL = "yolov8n-pose.pt"

# COCO 17 keypoint names (same order as model output)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

OUTPUT_DIR = "2d_pose"


def _pick_one_person(results) -> Optional[tuple]:
    """From pose results, return (keypoints_xy (17,2), keypoints_data (17,3) x,y,conf). Else None."""
    if results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None
    boxes = results[0].boxes
    keypoints = results[0].keypoints
    if boxes is None or len(boxes.xyxy) == 0:
        return None
    xyxy = boxes.xyxy.cpu().numpy()
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    idx = int(areas.argmax())
    kpt_xy = keypoints.xy[idx].cpu().numpy()  # (17, 2)
    kpt_data = keypoints.data[idx].cpu().numpy()  # (17, 3) x, y, conf
    return kpt_xy, kpt_data


def _draw_pose(frame, kpt_xy):
    """Draw skeleton and keypoints on frame. kpt_xy shape (17, 2)."""
    h, w = frame.shape[:2]
    for (i, j) in SKELETON:
        if i >= len(kpt_xy) or j >= len(kpt_xy):
            continue
        pt1 = (int(round(kpt_xy[i, 0])), int(round(kpt_xy[i, 1])))
        pt2 = (int(round(kpt_xy[j, 0])), int(round(kpt_xy[j, 1])))
        if 0 <= pt1[0] < w and 0 <= pt1[1] < h and 0 <= pt2[0] < w and 0 <= pt2[1] < h:
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
    for i in range(len(kpt_xy)):
        x, y = int(round(kpt_xy[i, 0])), int(round(kpt_xy[i, 1]))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def run(
    video_path: str,
    output_path: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    show: bool = False,
) -> Optional[str]:
    """
    Run 2D pose detection on video; at most one person per frame (largest bbox).
    Writes: (1) video with pose overlay, (2) JSON in 2d_pose/<stem>_pose.json with landmarks per frame.

    Args:
        video_path: Path to input video (e.g. from klipr2.get_clip() or file dialog).
        output_path: Optional. If None, writes beside input with '_pose' before extension.
        model_name: YOLOv8-pose model (e.g. yolov8n-pose.pt).
        show: If True, show OpenCV window during export (press q to quit).

    Returns:
        Path to output video with 2D pose drawn, or None on failure.
    """
    path = Path(video_path)
    if not path.is_file():
        return None
    if output_path is None:
        output_path = str(path.parent / f"{path.stem}_pose{path.suffix}")

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{path.stem}_pose.json"

    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        return None

    frames_data = []
    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(frame, verbose=False)
            one = _pick_one_person(results)
            if one is not None:
                kpt_xy, kpt_data = one
                _draw_pose(frame, kpt_xy)
                keypoints = []
                for i in range(len(KEYPOINT_NAMES)):
                    x, y, conf = float(kpt_data[i, 0]), float(kpt_data[i, 1]), float(kpt_data[i, 2])
                    keypoints.append({"name": KEYPOINT_NAMES[i], "x": x, "y": y, "conf": conf})
                frames_data.append({"frame": frame_index, "keypoints": keypoints})
            else:
                frames_data.append({"frame": frame_index, "keypoints": []})
            out.write(frame)
            frame_index += 1
            if show:
                cv2.imshow("S1 2D Pose", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        out.release()
        if show:
            cv2.destroyAllWindows()

    payload = {
        "fps": fps,
        "width": width,
        "height": height,
        "keypoint_names": KEYPOINT_NAMES,
        "num_frames": frame_index,
        "frames": frames_data,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    return output_path


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else None
    if not p:
        print("Usage: python S1_2dPoseDetect.py <video_path>")
        sys.exit(1)
    out = run(p, show=True)
    print(out or "Failed")
