"""Helpers for temporally aligned rolling history."""

from typing import Any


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
