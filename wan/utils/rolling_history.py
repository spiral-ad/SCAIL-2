"""Helpers for temporally aligned rolling history."""

from typing import Any

import torch


def latent_frames_for_pixel_overlap(
    pixel_frames: int,
    temporal_stride: int,
) -> int:
    """Return causal latent frames covering an aligned pixel overlap.

    Wan's causal VAE encodes timelines in chunks of ``1, stride, stride, ...``.
    A five-pixel overlap with temporal stride four therefore occupies two
    latent frames: the causal first-frame latent plus one four-frame latent.
    Direct latent reuse is only exact when the overlap ends on one of these
    chunk boundaries.
    """
    if pixel_frames <= 0:
        raise ValueError("pixel_frames must be positive")
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    if (pixel_frames - 1) % temporal_stride:
        raise ValueError(
            "direct latent history requires pixel overlap of the form "
            f"1 + n * temporal_stride; got pixel_frames={pixel_frames}, "
            f"temporal_stride={temporal_stride}"
        )
    return 1 + (pixel_frames - 1) // temporal_stride


def latent_span_for_pixel_segment(
    pixel_start: int,
    pixel_end: int,
    temporal_stride: int,
) -> tuple[int, int]:
    """Map an aligned pixel window onto the global causal latent timeline.

    Wan encodes a complete video as pixel groups ``[0], [1:5], [5:9], ...``.
    Rolling latent windows must slice that one global timeline rather than
    re-encode every pixel window with a fresh causal origin.
    """
    if pixel_start < 0 or pixel_end <= pixel_start:
        raise ValueError(
            "pixel segment must satisfy 0 <= pixel_start < pixel_end"
        )
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be positive")
    if pixel_start % temporal_stride:
        raise ValueError(
            "direct latent segment starts must align to temporal_stride; "
            f"got pixel_start={pixel_start}, "
            f"temporal_stride={temporal_stride}"
        )
    pixel_frames = pixel_end - pixel_start
    if (pixel_frames - 1) % temporal_stride:
        raise ValueError(
            "direct latent segment lengths must have the form "
            "1 + n * temporal_stride; "
            f"got pixel_frames={pixel_frames}, "
            f"temporal_stride={temporal_stride}"
        )
    latent_start = pixel_start // temporal_stride
    latent_frames = 1 + (pixel_frames - 1) // temporal_stride
    return latent_start, latent_start + latent_frames


def build_clean_history_mask(
    history_latent: Any,
    *,
    target_frames: int,
    height: int,
    width: int,
    channels: int = 4,
) -> tuple[Any, int]:
    """Build the model mask that identifies frozen clean history steps."""
    if history_latent.ndim != 4:
        raise ValueError("history_latent must have shape [C, T, H, W]")
    if target_frames <= 0 or height <= 0 or width <= 0 or channels <= 0:
        raise ValueError("history mask dimensions must be positive")
    history_t = min(int(history_latent.shape[1]), target_frames)
    if history_t <= 0:
        raise ValueError("history_latent must contain at least one frame")
    history_mask = torch.zeros(
        channels,
        target_frames,
        height,
        width,
        device=history_latent.device,
        dtype=torch.float32,
    )
    history_mask[:, :history_t] = 1
    return history_mask, history_t


def select_tail_history_latents(
    latent: Any,
    *,
    pixel_frames: int,
    temporal_stride: int,
) -> Any:
    """Select the denoised latent tail aligned to a pixel-frame overlap."""
    if latent.ndim != 4:
        raise ValueError("latent must have shape [C, T, H, W]")
    latent_frames = latent_frames_for_pixel_overlap(
        pixel_frames,
        temporal_stride,
    )
    if latent.shape[1] < latent_frames:
        raise ValueError(
            "latent timeline is shorter than requested history: "
            f"{latent.shape[1]} < {latent_frames}"
        )
    return latent[:, -latent_frames:].detach().contiguous()


def select_next_rolling_history(
    *,
    mode: str,
    segment_video: Any,
    final_latent: Any,
    pixel_frames: int,
    temporal_stride: int,
) -> tuple[Any, Any]:
    """Return ``(pixel_history, latent_history)`` for the next segment."""
    if mode == "pixel_reencode":
        if segment_video.ndim != 4:
            raise ValueError("segment_video must have shape [C, T, H, W]")
        if segment_video.shape[1] < pixel_frames:
            raise ValueError(
                "pixel timeline is shorter than requested history: "
                f"{segment_video.shape[1]} < {pixel_frames}"
            )
        pixel_history = (
            segment_video[:, -pixel_frames:].detach().contiguous()
        )
        return pixel_history, None
    if mode == "latent":
        latent_history = select_tail_history_latents(
            final_latent,
            pixel_frames=pixel_frames,
            temporal_stride=temporal_stride,
        )
        return None, latent_history
    raise ValueError(
        "mode must be 'pixel_reencode' or 'latent'"
    )
