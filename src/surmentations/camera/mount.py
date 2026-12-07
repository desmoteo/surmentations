"""The same camera aimed, levelled or lensed a little differently.

Physical model
--------------
A detector tuned on one camera's pictures has learned that camera's view:
where the horizon lies, how steeply the road is seen, how large a person is
at each row. Then the mount slips. Wind works a bracket loose, a ladder
knocks the housing, a technician re-aims it after cleaning, or the camera is
replaced by one with another lens; and at the next site it was never the
same to begin with. Appearance is unchanged and every object is somewhere
else, at another size and another slant, which no adaptation of colour or
texture corrects.

Part of that can be had exactly from one picture, and part cannot.

**A rotation can.** A camera turned about its own optical centre sees the
same rays; they only fall elsewhere on the sensor. The new picture is the
old one moved by a homography that depends on the rotation and the lens and
on nothing in the scene, no depth and no guess::

    x' ~ K' R K^-1 x

with ``K`` the old lens (its focal length in pixels, from the field of
view), ``R`` the rotation and ``K'`` the new lens. Tilted down, the horizon
rises and the ground's lines converge higher; panned, the view slides and
shears as it does through a real lens, not as a translation of the image
would; rolled, the horizon runs off level.

**A longer lens can** by the same formula: a focal length ``zoom`` times the
old magnifies about the principal point. A shorter one cannot, having to
show what was outside the frame.

**A move cannot.** A camera raised two metres up its mast sees over things
it used to see past: what each ray meets changes, and that is in no single
picture. Nothing here stands in for it. A steep, high mount has to be in
the training set as pictures taken from one.

Where the new view looks past the old frame there is nothing to show, and
a band of the frame's edge drawn out to fill it is a mark no camera makes
and a network learns in an epoch. A longer lens hides it: a ``zoom`` of 1.1
covers a slip of about three degrees at an 80 degree field of view. So the
lens is made as much longer than the one drawn as the slip needs for the
new view to lie inside the old (:func:`covering_zoom`), and no longer: a
camera knocked six degrees comes out looking six degrees aside through a
lens a fifth longer, which is the nearest view to its own that the picture
holds. ``keep_inside=False`` keeps the lens as drawn and repeats the
frame's edge where the view leaves it, as :class:`RollingShutter` does.

Masks are moved as the image is, by nearest neighbour; keypoints by the
same homography; a box becomes the box round where its four corners land,
clipped to the frame, and is dropped if it left the frame altogether.

A geometry given for the camera (:mod:`surmentations.perception.geometry`)
describes it before the shift: put this transform first in a pipeline, and
give the provider no fixed pitch if the pitch is what this draws.

Conventions as in the geometry module: tilt is positive when the camera
looks further down, pan when it turns to the right, roll when the horizon
runs downhill to the right in the picture.

Reference: Hartley, R., Zisserman, A. (2004). Multiple View Geometry in
Computer Vision, 2nd ed., section 8.4: a camera rotating about its centre.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

import cv2
import numpy as np
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transforms_interface import BaseTransformInitSchema
from albumentations.core.type_definitions import Targets
from pydantic import AfterValidator

from surmentations.base import CameraTransform, scene_fov
from surmentations.diagnostics import record_draw


def shift_homography(
    height: int,
    width: int,
    horizontal_fov_deg: float,
    pan_deg: float,
    tilt_deg: float,
    roll_deg: float,
    zoom: float,
) -> np.ndarray:
    """The ``3 x 3`` matrix taking a pixel of the frame to where the shifted camera puts it.

    ``K' R K^-1``: the pixel's ray through the old lens, turned into the
    new camera's axes, through the new lens. The principal point is the
    frame's centre and pixels are square.
    """
    focal = (width / 2.0) / float(np.tan(np.deg2rad(horizontal_fov_deg) / 2.0))
    centre_x, centre_y = (width - 1) / 2.0, (height - 1) / 2.0
    old = np.array([[focal, 0.0, centre_x], [0.0, focal, centre_y], [0.0, 0.0, 1.0]])
    new = np.array([[focal * zoom, 0.0, centre_x], [0.0, focal * zoom, centre_y], [0.0, 0.0, 1.0]])
    pan, tilt, roll = (float(np.deg2rad(angle)) for angle in (pan_deg, tilt_deg, roll_deg))
    # Camera axes: x to the right, y down, z out along the view. Each matrix
    # gives a ray's coordinates in the turned camera's axes.
    about_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]]
    )
    about_y = np.array(
        [[np.cos(pan), 0.0, -np.sin(pan)], [0.0, 1.0, 0.0], [np.sin(pan), 0.0, np.cos(pan)]]
    )
    about_z = np.array(
        [[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]]
    )
    matrix: np.ndarray = new @ about_z @ about_x @ about_y @ np.linalg.inv(old)
    return matrix / matrix[2, 2]


def _inside(matrix: np.ndarray, height: int, width: int) -> bool:
    """Whether the view ``matrix`` makes shows nothing from outside the frame."""
    back = np.linalg.inv(matrix)
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    )
    # A corner whose ray the old camera had behind it comes back with its
    # sign turned, to a place that means nothing.
    if (back[2, 0] * corners[:, 0] + back[2, 1] * corners[:, 1] + back[2, 2]).min() <= 0.0:
        return False
    from_x, from_y = move_points(back, corners[:, 0], corners[:, 1])
    return bool(
        from_x.min() >= -0.5
        and from_x.max() <= width - 0.5
        and from_y.min() >= -0.5
        and from_y.max() <= height - 0.5
    )


def covering_zoom(
    height: int,
    width: int,
    horizontal_fov_deg: float,
    pan_deg: float,
    tilt_deg: float,
    roll_deg: float,
    zoom: float,
) -> float:
    """The least lens, ``zoom`` or longer, through which the shifted view stays inside the frame.

    The new frame's four corners are followed back into the old picture:
    a homography takes straight lines to straight lines, so a frame whose
    corners all come from inside comes from inside altogether. Found by
    halving, to a thousandth; a turn no lens under sixteen times the old
    covers is given that.
    """

    def covered(by: float) -> bool:
        """Whether a lens ``by`` times the old keeps the turned view inside the frame."""
        matrix = shift_homography(
            height, width, horizontal_fov_deg, pan_deg, tilt_deg, roll_deg, by
        )
        return _inside(matrix, height, width)

    if covered(zoom):
        return zoom
    short, long = zoom, 2.0 * zoom
    while not covered(long) and long < 16.0 * zoom:
        short, long = long, 2.0 * long
    while long - short > 1e-3:
        middle = 0.5 * (short + long)
        short, long = (short, middle) if covered(middle) else (middle, long)
    return long


def _is_identity(matrix: np.ndarray, height: int, width: int) -> bool:
    """Whether no corner of the frame moves by a twentieth of a pixel."""
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    )
    moved_x, moved_y = move_points(matrix, corners[:, 0], corners[:, 1])
    return bool(np.hypot(moved_x - corners[:, 0], moved_y - corners[:, 1]).max() < 0.05)


def move_points(matrix: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where pixels ``(x, y)`` land under ``matrix``."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    scale = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    return (
        (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / scale,
        (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / scale,
    )


class MountShift(CameraTransform):
    """The camera turned about its own centre and given a longer lens, reprojected exactly.

    Args:
        pan_range_deg: how far the camera is turned to the right (negative,
            to the left), in degrees, drawn per call.
        tilt_range_deg: how far it is tilted further down (negative, up).
        roll_range_deg: how far it is rolled: positive runs the horizon
            downhill to the right.
        zoom_range: the new focal length as a multiple of the old, 1 or
            more, drawn per call. A longer lens also hides the edge a
            rotation uncovers.
        keep_inside: make the lens as much longer than the one drawn as the
            turn needs for the view to stay inside the picture. ``False``
            keeps it as drawn and repeats the frame's edge where the view
            leaves the picture.
        horizontal_fov_range_deg: the camera's field of view before the
            shift, drawn per call. Where the scene's is known it is used in
            its place.

    Targets:
        image, mask, bboxes, keypoints

    Image types:
        uint8, float32
    """

    _targets = (Targets.IMAGE, Targets.MASK, Targets.BBOXES, Targets.KEYPOINTS)

    # The output shows the scene from another aim: depth estimated for the
    # input is not the output's.
    preserves_scene_geometry = False
    # A resampling of positions: indifferent to what the pixels hold.
    requires_rgb = False

    class InitSchema(BaseTransformInitSchema):
        """The arguments of ``MountShift`` as Albumentations validates them: each
        range ordered low to high and within the bounds given here.
        """

        pan_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(-30.0, 30.0)),
        ]
        tilt_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(-30.0, 30.0)),
        ]
        roll_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(-30.0, 30.0)),
        ]
        zoom_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1.0, 4.0)),
        ]
        horizontal_fov_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(10.0, 150.0)),
        ]
        keep_inside: bool

    def __init__(
        self,
        pan_range_deg: tuple[float, float] = (-4.0, 4.0),
        tilt_range_deg: tuple[float, float] = (-4.0, 4.0),
        roll_range_deg: tuple[float, float] = (-3.0, 3.0),
        zoom_range: tuple[float, float] = (1.0, 1.2),
        horizontal_fov_range_deg: tuple[float, float] = (60.0, 100.0),
        keep_inside: bool = True,
        p: float = 0.5,
    ):
        """Store the ranges; each argument is described in the class docstring."""
        super().__init__(p=p)
        self.pan_range_deg = pan_range_deg
        self.tilt_range_deg = tilt_range_deg
        self.roll_range_deg = roll_range_deg
        self.zoom_range = zoom_range
        self.horizontal_fov_range_deg = horizontal_fov_range_deg
        self.keep_inside = keep_inside

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Draw the shift and work out its homography for this frame."""
        height, width = params["shape"][:2]
        fov_deg = scene_fov(data, self.py_random.uniform(*self.horizontal_fov_range_deg))
        pan = self.py_random.uniform(*self.pan_range_deg)
        tilt = self.py_random.uniform(*self.tilt_range_deg)
        roll = self.py_random.uniform(*self.roll_range_deg)
        zoom = self.py_random.uniform(*self.zoom_range)
        if self.keep_inside:
            zoom = covering_zoom(height, width, fov_deg, pan, tilt, roll, zoom)
        record_draw(pan_deg=pan, tilt_deg=tilt, roll_deg=roll, zoom=zoom, fov_deg=fov_deg)
        matrix = shift_homography(height, width, fov_deg, pan, tilt, roll, zoom)
        return {"matrix": None if _is_identity(matrix, height, width) else matrix}

    @property
    def targets(self) -> dict[str, Callable[..., Any]]:
        """Image, mask and masks are resampled; boxes and keypoints are moved with them."""
        return {
            **super().targets,
            "mask": self.apply_to_mask,
            "masks": self.apply_to_masks,
            "bboxes": self.apply_to_bboxes,
            "keypoints": self.apply_to_keypoints,
        }

    def apply(self, img: np.ndarray, matrix: np.ndarray | None, **params: Any) -> np.ndarray:
        """Resample the frame as the shifted camera sees it."""
        if matrix is None:
            return img
        return _warp(img, matrix, cv2.INTER_LINEAR)

    def apply_to_mask(
        self, mask: np.ndarray, matrix: np.ndarray | None, **params: Any
    ) -> np.ndarray:
        """Resample a mask with the image's homography, by nearest neighbour."""
        if matrix is None:
            return mask
        # Nearest neighbour: a mask holds labels, and interpolating between
        # two classes invents a third along every boundary.
        return _warp(mask, matrix, cv2.INTER_NEAREST)

    def apply_to_masks(self, masks: np.ndarray, *args: Any, **params: Any) -> np.ndarray:
        """Resample each mask of a stack as :meth:`apply_to_mask` does."""
        return np.stack([self.apply_to_mask(mask, **params) for mask in masks])

    def apply_to_keypoints(
        self, keypoints: np.ndarray, matrix: np.ndarray | None, **params: Any
    ) -> np.ndarray:
        """Move each keypoint to where the homography puts it."""
        if matrix is None or len(keypoints) == 0:
            return keypoints
        moved = keypoints.copy()
        moved[:, 0], moved[:, 1] = move_points(matrix, keypoints[:, 0], keypoints[:, 1])
        return moved

    def apply_to_bboxes(
        self, bboxes: np.ndarray, matrix: np.ndarray | None, **params: Any
    ) -> np.ndarray:
        """Boxes arrive normalised, ``[x_min, y_min, x_max, y_max, ...]``.

        A homography takes lines to lines, so a box's outline lands inside
        the figure its four corners make: the result is the box round
        those, clipped to the frame. A box with nothing left in the frame
        is dropped.
        """
        if matrix is None or len(bboxes) == 0:
            return bboxes
        height, width = params["shape"][:2]
        # Normalised edges to pixel centres and back: a box edge at 0 is the
        # outer edge of pixel 0, half a pixel before its centre.
        x = bboxes[:, [0, 2, 2, 0]] * width - 0.5
        y = bboxes[:, [1, 1, 3, 3]] * height - 0.5
        moved_x, moved_y = move_points(matrix, x, y)
        moved = bboxes.copy()
        moved[:, 0] = np.clip((moved_x.min(axis=1) + 0.5) / width, 0.0, 1.0)
        moved[:, 2] = np.clip((moved_x.max(axis=1) + 0.5) / width, 0.0, 1.0)
        moved[:, 1] = np.clip((moved_y.min(axis=1) + 0.5) / height, 0.0, 1.0)
        moved[:, 3] = np.clip((moved_y.max(axis=1) + 0.5) / height, 0.0, 1.0)
        inside = (moved[:, 2] > moved[:, 0]) & (moved[:, 3] > moved[:, 1])
        kept: np.ndarray = moved[inside]
        return kept


def _warp(array: np.ndarray, matrix: np.ndarray, interpolation: int) -> np.ndarray:
    """``array`` under ``matrix``, the edge repeated where the old frame had nothing."""
    height, width = array.shape[:2]
    warped: np.ndarray = cv2.warpPerspective(
        array,
        matrix,
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # OpenCV drops a trailing channel axis of one.
    return warped.reshape(array.shape)
