"""
S2_2dPoseTo3dPose - 2D-to-3D pose lifting.
Loads 2D pose JSON (from S1), normalizes, runs a temporal convolution model, saves 3D pose JSON.
Step 2 of pipeline: Video -> 2D pose -> 3D pose (this module) -> pose normalization -> trick classification.
"""

import json
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise ImportError("Install PyTorch: pip install torch")

# Same 17 COCO keypoint order as S1_2dPoseDetect (must align for pipeline).
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NUM_JOINTS = len(KEYPOINT_NAMES)

# Indices for normalization: hip center and shoulder center.
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6


def load_2d_pose_json(json_path: str) -> Tuple[np.ndarray, float, list]:
    """
    Load 2D pose JSON produced by S1 and convert to a canonical tensor.

    JSON parsing: Reads S1's format with top-level fps, keypoint_names, and frames.
    Each frame has "keypoints": list of {"name", "x", "y", "conf"}. We map by name
    into a fixed joint order (KEYPOINT_NAMES) to build (T, J, 2).

    Tensor preparation: For each frame we fill a Jx2 array; if a joint is missing
    or conf below threshold we use 0.0 so the sequence is contiguous (TCN can smooth).
    """
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"2D pose JSON not found: {json_path}")
    with open(path, "r") as f:
        data = json.load(f)

    frames_list = data.get("frames", [])
    keypoint_names = data.get("keypoint_names", KEYPOINT_NAMES)
    fps = float(data.get("fps", 30.0))

    T = len(frames_list)
    # Build (T, J, 2) in canonical order; missing/low-conf filled with 0.
    name_to_idx = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    pose_2d = np.zeros((T, NUM_JOINTS, 2), dtype=np.float32)
    conf_thresh = 0.25

    for t, frame_obj in enumerate(frames_list):
        kpts = frame_obj.get("keypoints", [])
        # Support S1 list-of-dicts: {"name": "nose", "x": ..., "y": ..., "conf": ...}
        if isinstance(kpts, list):
            for item in kpts:
                name = item.get("name")
                if name not in name_to_idx:
                    continue
                conf = item.get("conf", 1.0)
                if conf < conf_thresh:
                    continue
                j = name_to_idx[name]
                pose_2d[t, j, 0] = float(item.get("x", 0))
                pose_2d[t, j, 1] = float(item.get("y", 0))
        # Optional: dict-style {"left_ankle": [x, y], ...}
        elif isinstance(kpts, dict):
            for name, xy in kpts.items():
                if name not in name_to_idx or not isinstance(xy, (list, tuple)) or len(xy) < 2:
                    continue
                j = name_to_idx[name]
                pose_2d[t, j, 0] = float(xy[0])
                pose_2d[t, j, 1] = float(xy[1])

    return pose_2d, fps, keypoint_names


def normalize_pose_sequence(pose_2d: np.ndarray) -> np.ndarray:
    """
    Center 2D poses on hip midpoint and scale by torso length.
    Input/output shape: (T, J, 2). Uses left/right hip and shoulder indices.
    Frames with missing hip/shoulder get scale 1.0 and center 0 to avoid NaNs.
    """
    T, J, _ = pose_2d.shape
    out = np.zeros_like(pose_2d, dtype=np.float32)
    for t in range(T):
        left_hip = pose_2d[t, LEFT_HIP]
        right_hip = pose_2d[t, RIGHT_HIP]
        left_sh = pose_2d[t, LEFT_SHOULDER]
        right_sh = pose_2d[t, RIGHT_SHOULDER]
        hip_center = (left_hip + right_hip) * 0.5
        shoulder_center = (left_sh + right_sh) * 0.5
        torso_vec = shoulder_center - hip_center
        torso_length = np.sqrt((torso_vec ** 2).sum())
        if torso_length < 1e-6:
            torso_length = 1.0
        out[t] = (pose_2d[t] - hip_center) / torso_length
    return out


class PoseLifterModel(nn.Module):
    """
    Temporal convolution network for 2D->3D pose lifting.
    Input (batch, T, J, 2) -> flatten to (batch, T, J*2) -> 1D conv along time -> (batch, T, J*3) -> (batch, T, J, 3).
    VideoPose3D-style: stack of temporal conv blocks; no activation on last layer so z is unbounded.
    """

    def __init__(
        self,
        num_joints: int = NUM_JOINTS,
        in_dim: int = 2,
        out_dim: int = 3,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.in_dim = in_dim
        self.out_dim = out_dim
        C_in = num_joints * in_dim
        C_out = num_joints * out_dim
        layers = []
        for i in range(num_blocks):
            c_in = C_in if i == 0 else hidden_dim
            c_out = hidden_dim if i < num_blocks - 1 else C_out
            layers.append(
                nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(c_out),
                    nn.ReLU(inplace=True) if i < num_blocks - 1 else nn.Identity(),
                )
            )
        self.tcn = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, J, 2)
        batch, T, J, _ = x.shape
        x = x.reshape(batch, T, -1)   # (batch, T, J*2)
        x = x.transpose(1, 2)         # (batch, J*2, T) for Conv1d
        x = self.tcn(x)               # (batch, J*3, T)
        x = x.transpose(1, 2)         # (batch, T, J*3)
        x = x.reshape(batch, T, J, self.out_dim)
        return x


def predict_3d_pose(
    model: nn.Module,
    pose_2d: np.ndarray,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Model inference: normalized (T, J, 2) -> 3D (T, J, 3).
    Runs in eval mode, no grad; output is numpy (T, J, 3). Z is in normalized scale
    (can be denormalized later if needed).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    T, J, _ = pose_2d.shape
    x = torch.from_numpy(pose_2d).float().unsqueeze(0).to(device)  # (1, T, J, 2)
    with torch.no_grad():
        y = model(x)  # (1, T, J, 3)
    out = y.cpu().numpy().squeeze(0)
    return out


def save_3d_pose_json(
    output_path: str,
    pose_3d: np.ndarray,
    keypoint_names: list,
) -> None:
    """
    JSON export: write one object per frame with "frame" and "keypoints_3d".
    keypoints_3d is a dict mapping joint name to [x, y, z] (float lists).
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    T, J, _ = pose_3d.shape
    names = keypoint_names if len(keypoint_names) == J else KEYPOINT_NAMES[:J]
    frames_out = []
    for t in range(T):
        kpt_dict = {}
        for j in range(J):
            name = names[j] if j < len(names) else f"joint_{j}"
            kpt_dict[name] = [float(pose_3d[t, j, 0]), float(pose_3d[t, j, 1]), float(pose_3d[t, j, 2])]
        frames_out.append({"frame": t, "keypoints_3d": kpt_dict})
    payload = {"num_frames": T, "keypoint_names": names, "frames": frames_out}
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def convert_2d_json_to_3d(
    json_path: str,
    output_path: str,
    checkpoint_path: Optional[str] = None,
) -> None:
    """
    Load 2D pose JSON, normalize, run TCN pose lifter, save 3D pose JSON.
    If checkpoint_path is provided, load model state (so a trained checkpoint can replace random init).
    """
    # Load: JSON parsing -> (T, J, 2) and metadata
    pose_2d, fps, keypoint_names = load_2d_pose_json(json_path)
    if pose_2d.shape[0] == 0:
        raise ValueError("No frames in 2D pose JSON")
    T, J, _ = pose_2d.shape

    # Normalize: center on hip, scale by torso length
    pose_2d_norm = normalize_pose_sequence(pose_2d)

    # Model: build and optionally load checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PoseLifterModel(
        num_joints=J,
        in_dim=2,
        out_dim=3,
        hidden_dim=256,
        num_blocks=4,
        kernel_size=5,
    ).to(device)
    if checkpoint_path and Path(checkpoint_path).is_file():
        state = torch.load(checkpoint_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)

    # Inference: (T, J, 2) -> (T, J, 3)
    pose_3d = predict_3d_pose(model, pose_2d_norm, device)

    # Export: write output JSON
    save_3d_pose_json(output_path, pose_3d, keypoint_names)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python S2_2dPoseTo3dPose.py <json_2d_path> <output_3d_path>")
        sys.exit(1)
    convert_2d_json_to_3d(sys.argv[1], sys.argv[2])
