# landing_site_identification/optical_flow.py
# -*- coding: utf-8 -*-
"""
Optical-flow utilities for multi-frame flatness estimation (SafeUAV / Jetson Optimized).

Changes vs Original:
- Added 'min_motion_thresh' to handle hovering/static scenarios.
- Added absolute thresholding for CoV to avoid false positives in flat scenes.
- Optimized normalization to prevent division-by-zero artifacts.

API:
- farneback_flow_magnitude(...)
- stack_flow_magnitudes(...)
- cov_flatness_from_frames(...) -> (cov_map, conf_map, is_valid)
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _to_gray(img: np.ndarray, color_space: str = "RGB") -> np.ndarray:
    """Convert RGB/BGR or already-grayscale image to grayscale uint8."""
    if img.ndim == 2:  # already gray
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img
    if color_space.upper() == "RGB":
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif color_space.upper() == "BGR":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("color_space must be 'RGB' or 'BGR'")
    return gray


def _resize_if_needed(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    # INTER_AREA is better for downscaling
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


# Cache CUDA availability check to avoid overhead on every call
_cuda_flow_available: Optional[bool] = None


def _have_cuda_flow() -> bool:
    global _cuda_flow_available
    if _cuda_flow_available is not None:
        return _cuda_flow_available
    ok = False
    try:
        # Check if OpenCV has CUDA module and a device is present
        if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
            # Try constructing a Farneback instance to be absolutely sure
            if hasattr(cv2, "cuda_FarnebackOpticalFlow") and hasattr(cv2.cuda_FarnebackOpticalFlow, "create"):
                _ = cv2.cuda_FarnebackOpticalFlow.create()
                ok = True
    except Exception:
        ok = False
    _cuda_flow_available = ok
    return ok


# -----------------------------------------------------------------------------
# Core ops
# -----------------------------------------------------------------------------

def farneback_flow_magnitude(
        prev_img: np.ndarray,
        next_img: np.ndarray,
        *,
        color_space: str = "RGB",
        downscale: float = 1.0,
        use_cuda: bool = False,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        flags: int = 0,
) -> np.ndarray:
    """
    Compute dense optical flow magnitude.
    """
    if downscale <= 0:
        raise ValueError("downscale must be > 0")

    # Resize input on CPU
    prev_small = _resize_if_needed(prev_img, downscale)
    next_small = _resize_if_needed(next_img, downscale)

    prev_gray = _to_gray(prev_small, color_space=color_space)
    next_gray = _to_gray(next_small, color_space=color_space)

    H, W = next_img.shape[:2]

    # --- CUDA path ---
    if use_cuda and _have_cuda_flow():
        prev_gpu = cv2.cuda_GpuMat()
        next_gpu = cv2.cuda_GpuMat()
        # Upload is synchronous; for max perf consider using streams in a class
        prev_gpu.upload(prev_gray)
        next_gpu.upload(next_gray)

        fb = cv2.cuda_FarnebackOpticalFlow.create(
            numLevels=levels,
            pyrScale=pyr_scale,
            fastPyramids=False,
            winSize=winsize,
            numIters=iterations,
            polyN=poly_n,
            polySigma=poly_sigma,
            flags=flags,
        )
        flow_gpu = fb.calc(prev_gpu, next_gpu, None)
        flow = flow_gpu.download()
    else:
        # --- CPU path ---
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, next_gray, None,
            pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
        )

    # Compute magnitude
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # Compensate for downscaling:
    # If we downscale by 0.5, flow of 2px becomes 1px. We need to multiply by 2 (1/0.5).
    if downscale != 1.0:
        scale_fix = 1.0 / float(downscale)
        mag = mag * scale_fix
        mag = cv2.resize(mag, (W, H), interpolation=cv2.INTER_LINEAR)

    return mag.astype(np.float32)


def stack_flow_magnitudes(
        frames: List[np.ndarray],
        *,
        color_space: str = "RGB",
        downscale: float = 1.0,
        use_cuda: bool = True,
        **fb_kwargs,
) -> np.ndarray:
    """
    Compute |flow| magnitudes for consecutive pairs.
    """
    if len(frames) < 2:
        raise ValueError("Need at least 2 frames to compute optical flow.")

    mags = []
    # For loop over pairs
    for i in range(len(frames) - 1):
        mag = farneback_flow_magnitude(
            frames[i], frames[i + 1],
            color_space=color_space,
            downscale=downscale,
            use_cuda=use_cuda,
            **fb_kwargs,
        )
        mags.append(mag)
    return np.stack(mags, axis=0).astype(np.float32)  # [T-1, H, W]


def cov_flatness_from_frames(
        frames: List[np.ndarray],
        *,
        blur_sigma: float = 1.2,
        color_space: str = "RGB",
        normalize_per_pair: bool = True,
        cap: float = 5.0,
        downscale: float = 1.0,
        use_cuda: bool = False,
        # === CRITICAL NEW PARAMS FOR STATIC SCENES ===
        min_motion_thresh: float = 1.0,  # Min avg pixels/frame to consider valid
        abs_cov_thresh: float = 0.5,  # CoV above this is definitely rough
        **fb_kwargs,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Compute flatness.

    Returns:
        (cov_map, flat_conf_map, is_valid)
        - is_valid (bool): False if drone was static/hovering, making data useless.
    """
    mags = stack_flow_magnitudes(
        frames, color_space=color_space, downscale=downscale, use_cuda=use_cuda, **fb_kwargs
    )  # [T-1, H, W]

    H, W = mags.shape[1], mags.shape[2]

    # --- 1. Motion Gate (The Fix for Static Video) ---
    # If the drone isn't moving effectively, CoV is mathematically garbage (noise/epsilon).
    avg_motion = np.mean(mags)
    if avg_motion < min_motion_thresh:
        # Return zeros and False flag
        return (
            np.zeros((H, W), dtype=np.float32),
            np.zeros((H, W), dtype=np.float32),
            False
        )

    # --- 2. Robust Normalization ---
    if normalize_per_pair:
        eps = 1e-6
        Tm1 = mags.shape[0]
        stride = max(1, int(min(H, W) // 64))

        # Calculate median of each frame
        med = np.median(mags[:, ::stride, ::stride].reshape(Tm1, -1), axis=1) + eps

        # Prevent dividing by tiny numbers if motion is barely above threshold
        # We ensure the denominator is at least half the motion threshold to avoid explosion
        med = np.maximum(med, min_motion_thresh * 0.5)

        mags = mags / med[:, None, None]

    # --- 3. CoV Calculation ---
    mean = np.mean(mags, axis=0)
    std = np.std(mags, axis=0)
    eps = 1e-6

    # CoV = sigma / mu
    cov = (std / (mean + eps)).astype(np.float32)

    if cap is not None:
        cov = np.clip(cov, 0.0, float(cap))

    # --- 4. Hybrid Thresholding ---
    # Instead of purely relative percentile (which fails if everything is flat),
    # we use a mix or a fixed physical threshold.
    # Logic: 0.0 (Perfect) -> 1.0 (Confident)
    #        abs_cov_thresh (Rough) -> 0.0 (Not confident)

    # We allow the threshold to be slightly adaptive, but capped.
    # If the scene is super flat (p80=0.1), we verify with abs_cov_thresh.
    # If the scene is super rough (p80=2.0), we verify with abs_cov_thresh.

    # Simple linear mapping: 0 -> 100% conf, abs_thresh -> 0% conf
    flat_conf = np.clip((abs_cov_thresh - cov) / abs_cov_thresh, 0.0, 1.0).astype(np.float32)

    if blur_sigma and blur_sigma > 0:
        flat_conf = cv2.GaussianBlur(flat_conf, (0, 0), blur_sigma)

    return cov, flat_conf, True


def flatness_heatmap(flat_conf: np.ndarray) -> np.ndarray:
    """Convert flatness confidence [0,1] to a JET heatmap (uint8 BGR)."""
    vis = np.clip(flat_conf * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_JET)


# -----------------------------------------------------------------------------
# Main Test (Fixed with Texture)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"CUDA Available: {_have_cuda_flow()}")

    H, W = 480, 640

    # --- Test 1: Static Scene (Hovering) ---
    print("\nTest 1: Static Scene (Hovering)")
    frames = []
    base = np.zeros((H, W, 3), np.uint8)
    cv2.randn(base, 128, 30)  # 给画面加满纹理（模拟地面细节）

    for _ in range(3):
        frames.append(base.copy())  # 完全静止

    cov, conf, valid = cov_flatness_from_frames(frames, min_motion_thresh=1.0)
    print(f"Avg Motion: {np.mean(np.mean(frames, axis=0)):.4f} (approx)")  # 这里只是像素均值，不是光流
    print(f"Is Valid: {valid}")  # 预期: False

    # --- Test 2: Moving Scene (Translation) ---
    print("\nTest 2: Moving Scene")
    frames = []
    # 生成一个满屏纹理的图（模拟无人机看着草地）
    base_texture = np.zeros((H, W, 3), np.uint8)
    cv2.randn(base_texture, 128, 50)

    for t in range(4):  # 增加到4帧，数据更稳
        # 模拟相机向右平移 -> 画面内容整体向左移动 5 像素
        # 光流应该全图都是 5.0 左右
        M = np.float32([[1, 0, -5 * t], [0, 1, 0]])
        img = cv2.warpAffine(base_texture, M, (W, H))
        frames.append(img)

    cov, conf, valid = cov_flatness_from_frames(
        frames,
        min_motion_thresh=0.5,  # 稍微降低阈值以防万一
        use_cuda=_have_cuda_flow()
    )

    # 既然我们手动移了5个像素，平均光流应该接近 5.0
    # 注意：warpAffine 边缘会有黑边进入，会拉低一点平均值，但主体应该很大
    if valid:
        avg_flow = np.mean(stack_flow_magnitudes(frames, use_cuda=_have_cuda_flow()))
        print(f"Detected Avg Flow: {avg_flow:.2f} px")

    print(f"Is Valid: {valid}")  # 预期: True
    if valid:
        print(f"Mean Conf: {np.mean(conf):.3f}")