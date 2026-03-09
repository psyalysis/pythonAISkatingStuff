import tkinter as tk
from tkinter import filedialog
import klipr2
import S1_2dPoseDetect as to2dposeDetect
from pathlib import Path
from S2_2dPoseTo3dPose import convert_2d_json_to_3d

try:
    import cv2
    from PIL import Image, ImageTk
except ImportError:
    cv2 = None
    ImageTk = None


def _play_video_in_tk(video_path: str) -> None:
    """Open a Tkinter window and play the pose video once."""
    if not cv2 or not ImageTk:
        print("Install opencv-python and Pillow to show video.")
        return
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay_ms = int(1000 / fps)

    root = tk.Tk()
    root.title("2D Pose Video")
    root.configure(bg="#1e1e1e")
    label = tk.Label(root, bg="#1e1e1e")
    label.pack(padx=8, pady=8)
    stopped = [False]

    def on_closing():
        stopped[0] = True
        cap.release()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)

    def next_frame():
        if stopped[0]:
            return
        ret, frame = cap.read()
        if not ret:
            cap.release()
            root.destroy()
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        max_w, max_h = 960, 540
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img.thumbnail((max_w, max_h), resample)
        ph = ImageTk.PhotoImage(img)
        label.configure(image=ph)
        label.image = ph
        root.after(delay_ms, next_frame)

    root.after(0, next_frame)
    root.mainloop()


def main():
    video_path = None
    wants_to_clip = input("New Clip | Import Video (N/I): ").strip().lower()
    if wants_to_clip == "n":
        video_path = klipr2.get_clip()
        if video_path:
            print(video_path)
    elif wants_to_clip == "i":
        tk_root = tk.Tk()
        tk_root.withdraw()
        tk_root.attributes("-topmost", True)
        tk_root.update()
        clips_dir = Path(__file__).resolve().parent / "clips"
        video_path = filedialog.askopenfilename(
            title="Select Video File",
            initialdir=str(clips_dir),
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.webm *.flv *.wmv"), ("All files", "*.*")]
        )
        tk_root.destroy()
        if video_path:
            print(video_path)
        elif video_path == "":
            print("No file selected.")
    else:
        print("Invalid input")
        return

    if not video_path:
        return
    pose_video = to2dposeDetect.run(video_path)
    if pose_video:
        print("2D pose video:", pose_video)
        _play_video_in_tk(pose_video)
        # S2: 2D pose JSON -> 3D pose JSON (same stem as original video)
        stem = Path(video_path).stem
        json_2d = Path("2d_pose") / f"{stem}_pose.json"
        json_3d = Path("3d_pose") / f"{stem}.json"
        if json_2d.exists():
            json_3d.parent.mkdir(parents=True, exist_ok=True)
            convert_2d_json_to_3d(str(json_2d), str(json_3d))
            print("3D pose JSON:", json_3d)
    
if __name__ == "__main__":
    main()