"""MountShift: a rotation about the camera's centre, exact, with everything carried."""

from __future__ import annotations

import albumentations as A
import numpy as np
import pytest

from surmentations.camera import MountShift
from surmentations.camera.mount import covering_zoom, move_points, shift_homography

HEIGHT, WIDTH, FOV = 240, 320, 70.0
FOCAL = (WIDTH / 2.0) / np.tan(np.deg2rad(FOV) / 2.0)
CENTRE = ((WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0)


def _shift(**angles: float) -> MountShift:
    """A shift of exactly the angles given, through a lens of ``FOV``."""
    settings = {"pan": 0.0, "tilt": 0.0, "roll": 0.0, "zoom": 1.0, **angles}
    return MountShift(
        p=1.0,
        pan_range_deg=(settings["pan"], settings["pan"]),
        tilt_range_deg=(settings["tilt"], settings["tilt"]),
        roll_range_deg=(settings["roll"], settings["roll"]),
        zoom_range=(settings["zoom"], settings["zoom"]),
        horizontal_fov_range_deg=(FOV, FOV),
        keep_inside=False,
    )


def _matrix(**angles: float) -> np.ndarray:
    """The homography of a shift of exactly the angles given, through a lens of ``FOV``."""
    settings = {"pan": 0.0, "tilt": 0.0, "roll": 0.0, "zoom": 1.0, **angles}
    return shift_homography(
        HEIGHT, WIDTH, FOV, settings["pan"], settings["tilt"], settings["roll"], settings["zoom"]
    )


def test_a_camera_tilted_down_sees_what_was_ahead_higher_by_the_tangent() -> None:
    """The ray down the old axis lies ``tilt`` above the new one, so it is
    imaged ``f tan(tilt)`` above the centre. A translation of the picture
    by the same amount would put every other point in the wrong place: one
    at the frame's edge moves further."""
    x, y = move_points(_matrix(tilt=5.0), np.array([CENTRE[0]]), np.array([CENTRE[1]]))
    assert x[0] == pytest.approx(CENTRE[0], abs=1e-6)
    assert y[0] == pytest.approx(CENTRE[1] - FOCAL * np.tan(np.deg2rad(5.0)), abs=1e-6)
    _, lower = move_points(_matrix(tilt=5.0), np.array([CENTRE[0]]), np.array([HEIGHT - 1.0]))
    assert (HEIGHT - 1.0) - lower[0] > CENTRE[1] - y[0] + 1.0


def test_pan_and_roll_go_the_way_the_conventions_say() -> None:
    """Turned to the right, the scene slides left. Rolled positive, the
    horizon runs downhill to the right."""
    x, _ = move_points(_matrix(pan=4.0), np.array([CENTRE[0]]), np.array([CENTRE[1]]))
    assert x[0] == pytest.approx(CENTRE[0] - FOCAL * np.tan(np.deg2rad(4.0)), abs=1e-6)
    xs, ys = move_points(
        _matrix(roll=3.0), np.array([0.0, WIDTH - 1.0]), np.array([CENTRE[1], CENTRE[1]])
    )
    assert ys[1] > ys[0]
    slope = np.rad2deg(np.arctan2(ys[1] - ys[0], xs[1] - xs[0]))
    assert slope == pytest.approx(3.0, abs=1e-6)


def test_two_turns_are_one_turn_of_their_sum_and_back_is_back() -> None:
    """Rotations about one centre compose; nothing of the scene enters into
    it. An approximation by affine warps would not close."""
    twice = _matrix(tilt=3.0) @ _matrix(tilt=4.0)
    assert np.allclose(twice / twice[2, 2], _matrix(tilt=7.0), atol=1e-9)
    back = _matrix(pan=-6.0) @ _matrix(pan=6.0)
    assert np.allclose(back / back[2, 2], np.eye(3), atol=1e-9)


def test_a_longer_lens_magnifies_about_the_centre() -> None:
    xs, ys = move_points(
        _matrix(zoom=1.5), np.array([CENTRE[0] + 40.0]), np.array([CENTRE[1] - 20.0])
    )
    assert xs[0] == pytest.approx(CENTRE[0] + 60.0) and ys[0] == pytest.approx(CENTRE[1] - 30.0)


def test_masks_boxes_and_keypoints_go_where_the_picture_goes() -> None:
    """A painted rectangle, its mask, its box and its corners as keypoints:
    after the shift the box is the box of the painted pixels and the
    keypoints are on its corners. An image-only shift would leave every
    annotation where the object used to be."""
    image = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    left, top, right, bottom = 110, 80, 190, 150
    image[top:bottom, left:right] = (230, 60, 60)
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[top:bottom, left:right] = 1
    corners = [(left, top), (right - 1, top), (right - 1, bottom - 1), (left, bottom - 1)]
    pipeline = A.Compose(
        [_shift(pan=5.0, tilt=-4.0, roll=6.0, zoom=1.1)],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        seed=0,
    )
    out = pipeline(
        image=image, mask=mask, bboxes=[(left, top, right, bottom)], labels=[0], keypoints=corners
    )
    painted = out["image"][..., 0] > 150
    rows, columns = np.nonzero(painted)
    seen = (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1)
    assert np.allclose(np.array(out["bboxes"][0][:4]), np.array(seen), atol=1.6)
    # The mask covers what the paint covers, to the pixels along its edge.
    assert float((out["mask"].astype(bool) ^ painted).mean()) < 0.004
    # And each keypoint is at a corner of the painted figure.
    matrix = _matrix(pan=5.0, tilt=-4.0, roll=6.0, zoom=1.1)
    expected = np.stack(move_points(matrix, *np.array(corners, dtype=float).T), axis=1)
    assert np.allclose(np.array(out["keypoints"])[:, :2], expected, atol=1e-3)
    for x, y in expected:
        assert painted[
            int(round(y)) - 2 : int(round(y)) + 3, int(round(x)) - 2 : int(round(x)) + 3
        ].any()


def test_a_box_that_leaves_the_frame_is_dropped_and_one_cut_by_it_is_clipped() -> None:
    pipeline = A.Compose(
        [_shift(pan=-25.0)],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        seed=0,
    )
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    out = pipeline(
        image=image,
        bboxes=[
            (250.0, 100.0, 310.0, 160.0),
            (150.0, 100.0, 200.0, 160.0),
            (10.0, 90.0, 60.0, 150.0),
        ],
        labels=[0, 1, 2],
    )
    assert out["labels"] == [1, 2] or out["labels"] == [2]
    for box in out["bboxes"]:
        assert 0.0 <= box[0] < box[2] <= WIDTH and 0.0 <= box[1] < box[3] <= HEIGHT


def test_no_shift_is_the_frame_itself_and_any_channels_will_do() -> None:
    """A resampling by a twentieth of a pixel is a blur for nothing. And a
    shift moves positions, whatever the pixels hold: a one-channel frame
    is shifted as an RGB one is."""
    image = np.random.default_rng(0).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    assert _shift()(image=image)["image"] is image or np.array_equal(
        _shift()(image=image)["image"], image
    )
    grey = image[..., :1]
    out = _shift(tilt=5.0)(image=grey)["image"]
    assert out.shape == grey.shape and not np.array_equal(out, grey)
    # To a code value: the resampling of one channel and of three round
    # their sums in different orders on some processors (arm64 does).
    as_rgb = _shift(tilt=5.0)(image=image)["image"][..., 0]
    assert np.abs(out[..., 0].astype(int) - as_rgb.astype(int)).max() <= 1


def test_the_scenes_field_of_view_is_drawn_from_the_range() -> None:
    """A wider lens has a shorter focal length, so the same tilt moves the
    picture by fewer pixels."""

    def rise(fov: float) -> float:
        matrix = shift_homography(HEIGHT, WIDTH, fov, 0.0, 5.0, 0.0, 1.0)
        _, y = move_points(matrix, np.array([CENTRE[0]]), np.array([CENTRE[1]]))
        return float(CENTRE[1] - y[0])

    assert rise(100.0) < rise(60.0)
    assert rise(60.0) == pytest.approx(
        (WIDTH / 2) / np.tan(np.deg2rad(30.0)) * np.tan(np.deg2rad(5.0))
    )


def test_a_slip_is_hidden_by_as_much_more_lens_as_it_needs_and_no_more() -> None:
    """Past the frame's edge there is nothing to show, and the edge drawn
    out to fill the gap is a band of streaks no camera makes. The lens is
    lengthened until the view lies inside the picture: every pixel of the
    result is then a pixel of the scene, and a hundredth less lens would
    not have done. A lens drawn long enough already is left as drawn."""
    for pan, tilt, roll in ((6.0, 0.0, 0.0), (-3.0, 5.0, 0.0), (2.0, -2.0, 6.0)):
        zoom = covering_zoom(HEIGHT, WIDTH, FOV, pan, tilt, roll, 1.0)
        assert zoom > 1.0
        for by, inside in ((zoom, True), (zoom - 0.01, False)):
            back = np.linalg.inv(shift_homography(HEIGHT, WIDTH, FOV, pan, tilt, roll, by))
            x, y = move_points(
                back,
                np.array([0.0, WIDTH - 1.0, 0.0, WIDTH - 1.0]),
                np.array([0.0, 0.0, HEIGHT - 1.0, HEIGHT - 1.0]),
            )
            fits = (
                x.min() >= -0.5
                and x.max() <= WIDTH - 0.5
                and y.min() >= -0.5
                and y.max() <= HEIGHT - 0.5
            )
            assert fits == inside, (pan, tilt, roll, by)
    assert covering_zoom(HEIGHT, WIDTH, FOV, 1.0, 0.0, 0.0, 1.5) == 1.5
    assert covering_zoom(HEIGHT, WIDTH, FOV, 0.0, 0.0, 0.0, 1.0) == 1.0
    # In the picture: columns of a ramp stay a ramp to the edge, where the
    # edge repeated is a flat band.
    ramp = np.tile(np.linspace(0, 255, WIDTH).astype(np.uint8)[None, :, None], (HEIGHT, 1, 3))
    settings = {
        "pan_range_deg": (6.0, 6.0),
        "tilt_range_deg": (0.0, 0.0),
        "roll_range_deg": (0.0, 0.0),
        "zoom_range": (1.0, 1.0),
        "horizontal_fov_range_deg": (FOV, FOV),
        "p": 1.0,
    }
    kept = MountShift(**settings)(image=ramp)["image"][HEIGHT // 2, :, 0].astype(int)
    repeated = MountShift(keep_inside=False, **settings)(image=ramp)["image"][HEIGHT // 2, :, 0]
    assert (np.diff(kept) >= 0).all() and (np.diff(kept[-12:]) > 0).any()
    assert len(set(repeated[-12:].tolist())) == 1
