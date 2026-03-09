"""
Klipr2 - Skateboard Trick Video Editor
Single-file Tkinter app for downloading, previewing, and exporting trick clips.
"""

import os
import sys
import threading
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from tkinter import Tk, Frame, Label, Entry, Button, Canvas, Scale, StringVar, messagebox
from tkinter import ttk

try:
    import yt_dlp
    from moviepy.editor import VideoFileClip, concatenate_videoclips
    from PIL import Image, ImageTk
    from plyer import notification
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install requirements: pip install -r requirements.txt")
    sys.exit(1)


# Dark theme colors
BG_COLOR = "#2b2b2b"
FG_COLOR = "#e0e0e0"
BUTTON_BG = "#3c3f41"
BUTTON_FG = "#e0e0e0"
ENTRY_BG = "#3c3f41"
ENTRY_FG = "#e0e0e0"

TRICK_OPTIONS = ["ollie", "pop-shuv", "kickflip"]


class Klipr2App:
    """Main application class for Klipr2 video editor."""
    
    def __init__(self, root: Tk, exported_path_holder: Optional[list] = None) -> None:
        """
        Initialize the Klipr2 application.

        Args:
            root: Tkinter root window
            exported_path_holder: Optional list; when export completes, path is set as holder[0]
        """
        self.root = root
        self.exported_path_holder = exported_path_holder
        self.root.title("Klipr2")
        self.root.configure(bg=BG_COLOR)
        
        # Video state
        self.video_path: Optional[str] = None
        self.video_clip: Optional[VideoFileClip] = None
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.current_frame: int = 0
        self.start_marker: int = 0
        self.end_marker: int = 0
        
        # Playback state
        self.is_playing: bool = False
        self.playback_job: Optional[str] = None
        
        # Preview image + cache (frame_index -> PhotoImage), max 90 frames
        self.preview_image: Optional[ImageTk.PhotoImage] = None
        self._preview_cache: dict = {}
        self._preview_cache_max = 90
        self._preview_pending: Optional[str] = None  # after() id for throttle

        # Download folder
        self.downloads_folder = Path("downloads")
        self.downloads_folder.mkdir(exist_ok=True)
        
        # Export folder
        self.export_folder = Path("clips")
        self.export_folder.mkdir(parents=True, exist_ok=True)
        
        self._setup_ui()
        self._bind_keys()
    
    def _setup_ui(self) -> None:
        """Create and layout all UI elements."""
        # Row 0: URL input and download button
        url_frame = Frame(self.root, bg=BG_COLOR)
        url_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=10)
        url_frame.columnconfigure(0, weight=1)
        
        self.url_var = StringVar()
        url_entry = Entry(
            url_frame,
            textvariable=self.url_var,
            bg=ENTRY_BG,
            fg=ENTRY_FG,
            insertbackground=ENTRY_FG,
            font=("Arial", 10)
        )
        url_entry.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        
        download_btn = Button(
            url_frame,
            text="Download",
            command=self._on_download_click,
            bg=BUTTON_BG,
            fg=BUTTON_FG,
            font=("Arial", 10)
        )
        download_btn.grid(row=0, column=1)
        
        # Row 1: Video preview canvas
        self.canvas = Canvas(
            self.root,
            width=640,
            height=360,
            bg="#000000",
            highlightthickness=0
        )
        self.canvas.grid(row=1, column=0, padx=10, pady=10)
        
        # Row 2: Frame slider
        self.frame_slider = Scale(
            self.root,
            from_=0,
            to=100,
            orient="horizontal",
            command=self._on_slider_change,
            bg=BG_COLOR,
            fg=FG_COLOR,
            troughcolor=BUTTON_BG,
            highlightthickness=0,
            showvalue=False
        )
        self.frame_slider.grid(row=2, column=0, sticky="ew", padx=10, pady=5)
        
        # Row 3: Time labels
        label_frame = Frame(self.root, bg=BG_COLOR)
        label_frame.grid(row=3, column=0, padx=10, pady=5)
        
        self.start_label = Label(
            label_frame,
            text="Start: 00:00.000",
            bg=BG_COLOR,
            fg=FG_COLOR,
            font=("Arial", 10)
        )
        self.start_label.pack(side="left", padx=10)
        
        self.end_label = Label(
            label_frame,
            text="End: 00:00.000",
            bg=BG_COLOR,
            fg=FG_COLOR,
            font=("Arial", 10)
        )
        self.end_label.pack(side="left", padx=10)
        
        self.duration_label = Label(
            label_frame,
            text="Duration: 0.000 s",
            bg=BG_COLOR,
            fg=FG_COLOR,
            font=("Arial", 10)
        )
        self.duration_label.pack(side="left", padx=10)
        
        # Row 4: Pick trick name + Export button and progress bar
        export_frame = Frame(self.root, bg=BG_COLOR)
        export_frame.grid(row=4, column=0, padx=10, pady=10)
        
        Label(export_frame, text="Pick trick name", bg=BG_COLOR, fg=FG_COLOR, font=("Arial", 10)).pack(side="left", padx=(0, 5))
        self.trick_var = StringVar(value=TRICK_OPTIONS[0])
        self.trick_combo = ttk.Combobox(
            export_frame,
            textvariable=self.trick_var,
            values=TRICK_OPTIONS,
            state="readonly",
            width=12,
            font=("Arial", 10),
        )
        self.trick_combo.pack(side="left", padx=(0, 15))
        
        self.export_btn = Button(
            export_frame,
            text="Export (B)",
            command=self._on_export_click,
            bg=BUTTON_BG,
            fg=BUTTON_FG,
            font=("Arial", 10),
            state="disabled"
        )
        self.export_btn.pack(side="left", padx=5)
        
        self.progress_bar = ttk.Progressbar(
            export_frame,
            mode="indeterminate",
            length=200
        )
        self.progress_bar.pack(side="left", padx=5)
        
        # Row 5: Legend
        legend_text = "C/V = move start ±3fr | N/M = move end ±3fr | B = batch export"
        legend_label = Label(
            self.root,
            text=legend_text,
            bg=BG_COLOR,
            fg=FG_COLOR,
            font=("Arial", 9)
        )
        legend_label.grid(row=5, column=0, pady=5)
    
    def _bind_keys(self) -> None:
        """Bind keyboard shortcuts."""
        self.root.bind("<c>", lambda e: self._move_marker("start", -3))
        self.root.bind("<v>", lambda e: self._move_marker("start", 3))
        self.root.bind("<n>", lambda e: self._move_marker("end", -3))
        self.root.bind("<m>", lambda e: self._move_marker("end", 3))
        self.root.bind("<space>", lambda e: self._toggle_playback())
        self.root.bind("<b>", lambda e: self._on_export_click())
    
    def _on_download_click(self) -> None:
        """Handle download button click."""
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Warning", "Please enter a URL")
            return
        
        # Run download in background thread
        thread = threading.Thread(target=self._download_video, args=(url,))
        thread.daemon = True
        thread.start()
    
    def _download_video(self, url: str) -> None:
        """
        Download video from URL using yt-dlp.
        
        Args:
            url: Video URL to download
        """
        try:
            # Show progress
            self.root.after(0, lambda: self.progress_bar.start())
            
            ydl_opts = {
                "format": "best[height<=720][ext=mp4]/best[height<=720]/best[ext=mp4]/best",
                "outtmpl": str(self.downloads_folder / "%(title)s.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = ydl.prepare_filename(info)
                
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self._load_video(filename))
            #self.root.after(0, lambda: messagebox.showinfo("Success", "Video downloaded!"))
            
        except Exception as e:
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: messagebox.showerror("Error", f"Download failed: {str(e)}"))
    
    def _load_video(self, video_path: str) -> None:
        """
        Load video file for preview and editing.
        
        Args:
            video_path: Path to video file
        """
        try:
            # Close previous video if any
            if self.video_clip:
                self.video_clip.close()
            
            self.video_path = video_path
            self._preview_cache.clear()
            self.video_clip = VideoFileClip(video_path)
            self.fps = self.video_clip.fps
            self.total_frames = int(self.video_clip.duration * self.fps)
            
            # Initialize markers
            self.current_frame = 0
            self.start_marker = 0
            self.end_marker = self.total_frames - 1
            
            # Update UI
            self.frame_slider.configure(to=self.total_frames - 1)
            self.frame_slider.set(0)
            self.export_btn.configure(state="normal")
            
            self._update_preview()
            self._update_labels()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load video: {str(e)}")
    
    def _update_preview(self) -> None:
        """Update canvas with current frame (uses cache when possible)."""
        if not self.video_clip:
            return
        self._preview_pending = None
        try:
            idx = self.current_frame
            if idx in self._preview_cache:
                self.preview_image = self._preview_cache[idx]
            else:
                time_seconds = idx / self.fps
                frame = self.video_clip.get_frame(time_seconds)
                img = Image.fromarray(frame)
                img = img.resize((640, 360), Image.BILINEAR)
                from PIL import ImageDraw
                draw = ImageDraw.Draw(img)
                if idx == self.start_marker:
                    draw.rectangle([(0, 0), (640, 5)], fill="#00ff00")
                if idx == self.end_marker:
                    draw.rectangle([(0, 355), (640, 360)], fill="#ff0000")
                self.preview_image = ImageTk.PhotoImage(img)
                self._preview_cache[idx] = self.preview_image
                if len(self._preview_cache) > self._preview_cache_max:
                    oldest = min(self._preview_cache.keys())
                    del self._preview_cache[oldest]
            self.canvas.delete("all")
            self.canvas.create_image(320, 180, image=self.preview_image)
        except Exception as e:
            print(f"Preview error: {e}")
    
    def _update_labels(self) -> None:
        """Update time labels."""
        if not self.video_clip:
            return
        
        start_time = self.start_marker / self.fps
        end_time = self.end_marker / self.fps
        duration = end_time - start_time
        
        self.start_label.config(text=f"Start: {self._format_time(start_time)}")
        self.end_label.config(text=f"End: {self._format_time(end_time)}")
        self.duration_label.config(text=f"Duration: {duration:.3f} s")
    
    def _format_time(self, seconds: float) -> str:
        """
        Format time as MM:SS.mmm.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted time string
        """
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:06.3f}"
    
    def _on_slider_change(self, value: str) -> None:
        """Handle slider position change (throttled preview)."""
        if not self.video_clip:
            return
        self._stop_playback()
        self.current_frame = int(float(value))
        if self._preview_pending:
            self.root.after_cancel(self._preview_pending)
        self._preview_pending = self.root.after(50, self._update_preview)
    
    def _move_marker(self, marker: str, frames: int) -> None:
        """
        Move start or end marker by specified frames.
        
        Args:
            marker: "start" or "end"
            frames: Number of frames to move (positive or negative)
        """
        if not self.video_clip:
            return
        
        self._stop_playback()
        
        if marker == "start":
            self.start_marker = max(0, min(self.start_marker + frames, self.end_marker))
            self.current_frame = self.start_marker
        else:  # end
            self.end_marker = max(self.start_marker, min(self.end_marker + frames, self.total_frames - 1))
            self.current_frame = self.end_marker
        
        self.frame_slider.set(self.current_frame)
        self._update_preview()
        self._update_labels()
    
    def _toggle_playback(self) -> None:
        """Toggle video playback."""
        if not self.video_clip:
            return
        
        if self.is_playing:
            self._stop_playback()
        else:
            self._start_playback()
    
    def _start_playback(self) -> None:
        """Start playing video from current frame."""
        if self.is_playing:
            return
        
        self.is_playing = True
        self.current_frame = 0  # Start from beginning
        self._play_next_frame()
    
    def _stop_playback(self) -> None:
        """Stop video playback."""
        if self.playback_job:
            self.root.after_cancel(self.playback_job)
            self.playback_job = None
        self.is_playing = False
    
    def _play_next_frame(self) -> None:
        """Play next frame in sequence."""
        if not self.is_playing or not self.video_clip:
            return
        
        if self.current_frame >= self.total_frames - 1:
            self._stop_playback()
            return
        
        self.current_frame += 1
        self.frame_slider.set(self.current_frame)
        self._update_preview()
        
        # Schedule next frame
        delay = int(1000 / self.fps)
        self.playback_job = self.root.after(delay, self._play_next_frame)
    
    def _on_export_click(self) -> None:
        """Handle export button click."""
        if not self.video_clip:
            return
        trick_name = self.trick_var.get().strip().lower().replace(" ", "-")
        if trick_name not in TRICK_OPTIONS:
            trick_name = TRICK_OPTIONS[0]
        thread = threading.Thread(target=self._export_video, args=(trick_name,))
        thread.daemon = True
        thread.start()
    
    def _export_video(self, trick_name: str) -> None:
        """Export video with speed ramp and trimming."""
        try:
            self.root.after(0, lambda: self.progress_bar.start())
            self.root.after(0, lambda: self.export_btn.configure(state="disabled"))
            
            # Calculate times
            start_time = self.start_marker / self.fps
            end_time = self.end_marker / self.fps
            
            # Trim with 0.5s padding
            pre_start = max(0, start_time - 0.5)
            post_end = min(self.video_clip.duration, end_time + 0.5)
            
            # Extract segments
            pre_roll = self.video_clip.subclip(pre_start, start_time)
            trick = self.video_clip.subclip(start_time, end_time)
            post_roll = self.video_clip.subclip(end_time, post_end)
            
            # Apply speed modifications
            # Pre-roll: 100% speed (no change)
            # Trick: 40% speed (slowmo = 1/0.4 = 2.5x slower)
            trick_slow = trick.speedx(0.4)
            # Post-roll: 100% speed (no change)
            
            # Concatenate
            final_clip = concatenate_videoclips([pre_roll, trick_slow, post_roll])
            
            # Output path: trickname_1.mp4, trickname_2.mp4, ...
            existing = list(self.export_folder.glob(f"{trick_name}_*.mp4"))
            nums = []
            for p in existing:
                try:
                    nums.append(int(p.stem.rsplit("_", 1)[1]))
                except (ValueError, IndexError):
                    pass
            next_num = max(nums, default=0) + 1
            output_path = self.export_folder / f"{trick_name}_{next_num}.mp4"
            
            # Export (ultrafast preset + multi-thread for much faster encode)
            final_clip.write_videofile(
                str(output_path),
                codec="libx264",
                fps=30,
                preset="ultrafast",
                audio_codec="aac",
                logger=None,
                ffmpeg_params=["-threads", "0"],
            )
            
            # Cleanup
            pre_roll.close()
            trick.close()
            trick_slow.close()
            post_roll.close()
            final_clip.close()
            
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.export_btn.configure(state="normal"))
            if self.exported_path_holder is not None:
                self.exported_path_holder.append(str(output_path))
            self.root.after(0, lambda: self._show_notification(str(output_path)))
            
        except Exception as e:
            self.root.after(0, lambda: self.progress_bar.stop())
            self.root.after(0, lambda: self.export_btn.configure(state="normal"))
            self.root.after(0, lambda: messagebox.showerror("Error", f"Export failed: {str(e)}"))
    
    def _show_notification(self, output_path: str) -> None:
        """
        Show system notification when export is complete.
        
        Args:
            output_path: Path to exported file
        """
        try:
            notification.notify(
                title="Klipr2 - Export Complete",
                message=f"Video saved to:\n{output_path}",
                app_name="Klipr2",
                timeout=10
            )
        except Exception:
            pass  # Notification not critical
        
        messagebox.showinfo("Export Complete", f"Video saved to:\n{output_path}")


def get_clip() -> Optional[str]:
    """
    Open the Klipr2 app; when the user exports a clip, return its path.
    Returns None if the window is closed without exporting.
    """
    exported_path_holder: list = []
    root = Tk()
    root.resizable(False, False)
    app = Klipr2App(root, exported_path_holder)
    root.mainloop()
    return exported_path_holder[-1] if exported_path_holder else None


if __name__ == "__main__":
    get_clip()

