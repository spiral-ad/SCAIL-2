import importlib.util
from pathlib import Path

import pytest
import torch

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "wan"
    / "utils"
    / "rolling_history.py"
)
SPEC = importlib.util.spec_from_file_location("rolling_history", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
ROLLING_HISTORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ROLLING_HISTORY)

latent_frames_for_pixel_overlap = (
    ROLLING_HISTORY.latent_frames_for_pixel_overlap
)
select_tail_history_latents = ROLLING_HISTORY.select_tail_history_latents
select_next_rolling_history = ROLLING_HISTORY.select_next_rolling_history


@pytest.mark.parametrize(
    ("pixel_frames", "expected"),
    [(1, 1), (5, 2), (9, 3)],
)
def test_latent_frames_follow_causal_vae_timeline(
    pixel_frames,
    expected,
):
    assert latent_frames_for_pixel_overlap(pixel_frames, 4) == expected


def test_unaligned_overlap_is_rejected():
    with pytest.raises(ValueError, match="1 \\+ n \\* temporal_stride"):
        latent_frames_for_pixel_overlap(2, 4)


def test_select_tail_history_latents_keeps_aligned_tail():
    latent = torch.arange(1 * 6 * 2 * 2).reshape(1, 6, 2, 2)

    history = select_tail_history_latents(
        latent,
        pixel_frames=5,
        temporal_stride=4,
    )

    assert history.shape == (1, 2, 2, 2)
    torch.testing.assert_close(history, latent[:, -2:])
    assert history.is_contiguous()
    assert not history.requires_grad


def test_pixel_reencode_mode_preserves_decoded_frame_tail():
    video = torch.arange(1 * 9 * 2 * 2).reshape(1, 9, 2, 2)
    latent = torch.zeros(1, 3, 1, 1)

    pixel_history, latent_history = select_next_rolling_history(
        mode="pixel_reencode",
        segment_video=video,
        final_latent=latent,
        pixel_frames=5,
        temporal_stride=4,
    )

    torch.testing.assert_close(pixel_history, video[:, -5:])
    assert latent_history is None


def test_latent_mode_skips_decoded_frame_tail():
    video = torch.zeros(1, 9, 2, 2)
    latent = torch.arange(1 * 3 * 2 * 2).reshape(1, 3, 2, 2)

    pixel_history, latent_history = select_next_rolling_history(
        mode="latent",
        segment_video=video,
        final_latent=latent,
        pixel_frames=5,
        temporal_stride=4,
    )

    assert pixel_history is None
    torch.testing.assert_close(latent_history, latent[:, -2:])
