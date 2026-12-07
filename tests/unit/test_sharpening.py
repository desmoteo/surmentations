"""EdgeEnhancement: halos beside edges, grain hardened, flat areas left flat."""

from __future__ import annotations

import numpy as np

from surmentations.camera import EdgeEnhancement
from surmentations.camera.sharpening import enhance_edges


def _edge(width: int = 192, low: int = 70, high: int = 170) -> np.ndarray:
    """A dark half and a bright half, meeting down the middle."""
    frame = np.full((48, width, 3), low, dtype=np.uint8)
    frame[:, width // 2 :] = high
    return frame


def _sharpen(frame: np.ndarray, **settings: object) -> np.ndarray:
    """Sharpened at a gain of 2 and a radius of 3, with no coring and no limit, unless changed."""
    arguments: dict[str, object] = {
        "gain_range": (2.0, 2.0),
        "radius_range_px": (3.0, 3.0),
        "coring_range": (0.0, 0.0),
        "overshoot_range": (1.0, 1.0),
        **settings,
    }
    transform = EdgeEnhancement(p=1.0, **arguments)
    transform.set_random_seed(0)
    return transform(image=frame)["image"]


def test_an_edge_gets_a_bright_line_on_its_bright_side_and_a_dark_one_on_its_dark() -> None:
    """Sharpening pushes the two sides of an edge apart, each past its own
    level. A blur's opposite would steepen the edge and overshoot nothing;
    a contrast change would move the flat areas too."""
    frame = _edge(width=1920)
    out = _sharpen(frame, radius_range_px=(3.0, 3.0)).astype(np.int32)
    row = out[24, :, 1]
    middle = 960
    assert row[middle : middle + 6].max() > 170 + 25
    assert row[middle - 6 : middle].min() < 70 - 25
    # Far from the edge nothing has moved.
    assert np.array_equal(out[:, :800], frame[:, :800])
    assert np.array_equal(out[:, 1120:], frame[:, 1120:])


def test_the_halo_is_as_wide_as_the_blur_at_any_frame_size() -> None:
    """The radius is in the frame's own pixels: a camera sharpens each stream
    at its size, so a sub-stream's halos are as many pixels across as the
    main stream's. A radius that shrank with the frame would leave a frame
    of training size, where most of this is used, with none."""

    def halo_width(width: int, radius: float) -> int:
        out = _sharpen(_edge(width=width), radius_range_px=(radius, radius)).astype(np.int32)
        row = out[24, :, 1]
        return int((row > 172).sum())

    narrow, wide = halo_width(1920, 1.5), halo_width(1920, 4.0)
    assert 1.8 < wide / narrow < 3.6
    assert halo_width(320, 4.0) == wide


def test_coring_leaves_faint_texture_alone_and_still_outlines_an_edge() -> None:
    """Detail under the threshold is taken for noise. Without coring the
    grain of a flat wall is multiplied with everything else."""
    rng = np.random.default_rng(1)
    frame = _edge(width=1920).astype(np.float32)
    frame += rng.normal(0.0, 1.5, frame.shape[:2])[..., None]
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    flat = (slice(None), slice(100, 700))

    raw = _sharpen(frame, radius_range_px=(2.0, 2.0)).astype(np.float32)
    cored = _sharpen(frame, radius_range_px=(2.0, 2.0), coring_range=(0.03, 0.03)).astype(
        np.float32
    )
    grain = float(frame[flat].astype(np.float32).std())
    assert float(raw[flat].std()) > 2.0 * grain
    assert float(cored[flat].std()) < 1.15 * grain
    assert cored[24, 960:966, 1].max() > 170 + 15


def test_the_limiter_holds_a_halo_to_the_depth_allowed() -> None:
    """Past the brightest and darkest of its neighbourhood by the margin and
    no more, however high the gain."""
    frame = _edge(width=1920)
    out = _sharpen(
        frame, gain_range=(6.0, 6.0), radius_range_px=(2.0, 2.0), overshoot_range=(0.05, 0.05)
    ).astype(np.int32)
    assert out.max() <= 170 + round(0.05 * 255) + 1
    assert out.min() >= 70 - round(0.05 * 255) - 1
    assert out.max() > 170 + 8


def test_the_step_is_a_luma_step_the_same_in_every_channel() -> None:
    """A camera sharpens luma. Sharpening each channel by itself fringes
    every coloured edge with the complement of what is beside it."""
    encoded = np.zeros((32, 64, 3), dtype=np.float32)
    encoded[:, :32] = (0.8, 0.2, 0.2)
    encoded[:, 32:] = (0.2, 0.8, 0.7)
    step = enhance_edges(encoded, 2.0, 2.0, 0.0, 1.0) - encoded
    assert float(np.abs(step).max()) > 0.02
    assert np.allclose(step[..., 0], step[..., 1], atol=1e-6)
    assert np.allclose(step[..., 1], step[..., 2], atol=1e-6)


def test_no_gain_is_no_change_and_float_frames_come_back_float() -> None:
    frame = _edge()
    assert np.array_equal(_sharpen(frame, gain_range=(0.0, 0.0)), frame)
    as_float = frame.astype(np.float32) / 255.0
    out = _sharpen(as_float, radius_range_px=(3.0, 3.0))
    assert out.dtype == np.float32 and out.shape == as_float.shape
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    assert not np.array_equal(out, as_float)
