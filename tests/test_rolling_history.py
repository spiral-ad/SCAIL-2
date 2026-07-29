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
latent_span_for_pixel_segment = (
    ROLLING_HISTORY.latent_span_for_pixel_segment
)
build_clean_history_mask = ROLLING_HISTORY.build_clean_history_mask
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


def test_pixel_windows_map_to_overlapping_global_latent_windows():
    first = latent_span_for_pixel_segment(0, 81, 4)
    second = latent_span_for_pixel_segment(76, 157, 4)
    third = latent_span_for_pixel_segment(152, 233, 4)

    assert first == (0, 21)
    assert second == (19, 40)
    assert third == (38, 59)
    assert first[1] - second[0] == 2
    assert second[1] - third[0] == 2


def test_carried_latent_tail_matches_next_global_conditioning_prefix():
    global_timeline = torch.arange(78)
    first = latent_span_for_pixel_segment(0, 81, 4)
    second = latent_span_for_pixel_segment(76, 157, 4)

    first_window = global_timeline[first[0]:first[1]]
    second_window = global_timeline[second[0]:second[1]]

    torch.testing.assert_close(first_window[-2:], second_window[:2])


def test_dropping_latent_overlap_reconstructs_global_timeline():
    global_timeline = torch.arange(78)
    spans = [
        latent_span_for_pixel_segment(start, start + 81, 4)
        for start in (0, 76, 152, 228)
    ]
    windows = [
        global_timeline[start:end]
        for start, end in spans
    ]

    reconstructed = torch.cat(
        [windows[0], *(window[2:] for window in windows[1:])]
    )

    torch.testing.assert_close(reconstructed, global_timeline)


@pytest.mark.parametrize(
    ("pixel_start", "pixel_end"),
    [(75, 156), (76, 156)],
)
def test_unaligned_pixel_segments_are_rejected(pixel_start, pixel_end):
    with pytest.raises(ValueError, match="direct latent segment"):
        latent_span_for_pixel_segment(pixel_start, pixel_end, 4)


def test_clean_history_mask_marks_direct_latents():
    history = torch.zeros(16, 2, 4, 5)

    mask, history_t = build_clean_history_mask(
        history,
        target_frames=21,
        height=4,
        width=5,
    )

    assert history_t == 2
    assert mask.shape == (4, 21, 4, 5)
    assert mask.dtype == torch.float32
    assert torch.all(mask[:, :2] == 1)
    assert torch.all(mask[:, 2:] == 0)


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
