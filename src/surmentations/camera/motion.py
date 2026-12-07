"""What a camera does to the things that were moving: a slow shutter's
smear, a noise filter's trail, a two-exposure picture's double.

Physical model
--------------
A photograph has no motion in it, and a surveillance stream is of little
else. Three stages of a camera each take a stretch of time and fold it into
one frame, and each leaves what moved in that time looking as nothing in a
still photograph does:

**The shutter.** By day it is open a thousandth of a second and nothing
moves in that. After dark the auto-exposure opens it as far as it is
allowed, a twenty-fifth or a twelfth of a second, since every doubling
halves the gain and the noise with it. A car at 50 km/h crosses 1.1 m in a
twelfth of a second. What the sensor records is the scene averaged over the
exposure: the background as it was, and the car as a smear of its own
length, through which the road behind shows at both ends. How much shows
is exact: a pixel's share of the background is the share of the exposure
for which the mover was not in front of it (Jia 2007), so the mover's
cover, spread along its path as its light is, is its transparency.

Under a rolling shutter the rows are also read one after another, and a
mover has moved on by the time its lower rows are read: it leans, by its
speed times the share of the readout its height takes (Liang et al. 2008).
:class:`~surmentations.camera.rolling_shutter.RollingShutter` is the same
thing for the whole frame, when it is the camera that moves.

**The temporal noise filter.** 3D-NR averages each frame into the last:
``out = frame + w * a * (previous_out - frame)``, with ``w`` the nearer 1
the darker the scene. A still background loses its noise. A mover would
leave an echo at each place it was, each weaker than the one before by
``w``, and to prevent that the filter watches for motion: ``a`` falls to
nothing where the new frame differs from the old output by more than the
noise could account for (Dubois and Sabri 1984; Brailean et al. 1995). The
difference is taken over a few pixels round each one, so that noise alone
does not pass for motion, and by its size: an edge with a brighter thing
on one side and a darker on the other is motion, though the two
differences would cancel. So a bright car on a dark road passes clean, and
what trails is what the filter cannot tell from noise, a mover close in
brightness to what is behind it: the grey comet tail behind a walker in
night footage, one-sided, pointing back the way it came. It is run here as
it runs in a camera, frame after frame on the frames leading up to this
one, each with the mover a frame's travel further back.

**The two exposures of a WDR picture.** A wide-dynamic-range sensor of the
staggered kind, which is most of them, takes a long exposure and then a
short one ``ratio`` times shorter, the short starting as the long is read,
and builds the picture of the long one up to where it clips and of the
short one above (Solhusvik et al. 2013). The middles of the two are half
their sum apart, and the scene has moved in between. Where a mover crossed
a pixel during the long exposure the long capture holds a mixture of mover
and background; if that mixture clips, the pixel is taken from the short
capture, which saw the mover somewhere else, and if it does not, the
mixture itself is the picture. Hence what that paper lists: ghosts, grey
where a dark thing passed over a bright ground, and colour where the three
channels of one pixel clip differently and are taken from different
moments. A split-pixel sensor exposes both at once and has none of it.

One mechanism does all three. The frame is taken apart into a background and
a layer for each mover; a frame at another moment is the same layers with
each mover displaced by its velocity times the time; and each stage is a
sum of such frames, weighted as that stage weights them. In linear light,
since it is radiance that a sensor adds up. The stages are run in a
camera's order: each frame the noise filter sees is a whole capture, WDR
pair and all.

What is not in the photograph, and where it comes from
------------------------------------------------------
**Which things are movers** is read: the pixels the scene's labels call
vehicle or person (:mod:`surmentations.perception.labels`), one mover to
each connected piece, or to each vehicle where the provider has a vehicle
reader to tell touching ones apart. Without a reader a piece that fills
under half of its box is taken for several vehicles run together, a queue
or a car park, and left alone. So this transform needs a depth provider
with a label estimator, and with none it leaves the frame as it is. A
vehicle takes its shadow with it: the ground just under and beside it that
is darker than the ground further off is part of the mover.

**Whether and how they move** is drawn, and this is the invention the rest
of the library declines: a parked car and a moving one are the same pixels.
A share of the movers is drawn to be moving, and each of those a speed
from the range for its kind. The way a vehicle goes is not drawn but read,
since a car smeared across its own length is a car sliding sideways, which
no footage shows:

* **Along its road**, where it stands on one. From the vehicle's foot the
  road's label is followed along a fan of directions to where it ends, each
  length taken over the ground and not the picture, and the road's line is
  the direction it is longest in (:func:`road_course`). A junction or a
  square, as long one way as another, has no line.
* **Along its own length** otherwise. The shape of its box says how far
  that lies off the line of sight: a car end-on is a box as wide as a car
  is wide, side-on as wide as it is long, and from above taller by as much
  of its roof as the camera looks down on (:func:`viewing_angle`); the lean
  of its outline says to which side.
* **Forwards.** A vehicle whose rear the reader sees is going away and one
  whose front it sees is coming; one it could not read, or with no reader,
  goes either way.

A few degrees are drawn on top, a change of lane. A person may walk any
way.

**How far that is in pixels** is geometry and not drawn. The mover stands
at the distance the depth map gives, the ground lies as the camera's pitch
puts it, and the velocity is projected through the lens: a car across the
view at 20 m moves ten times as many pixels as one at 200 m, and one coming
straight at the camera hardly any.

**What was behind a mover** is not in the picture either, and a smear
shows a little of it at both ends. It is filled in from the pixels round
the mover, smoothly, which is right for a road and wrong for a mover
standing in front of a fence.

**What is in front of a mover** stays there. A pole, a sign or a parked
car between the camera and a passing vehicle hides its smear and its trail
as it hid the vehicle: whatever stands on the ground and reads an eighth
nearer than the mover in the depth map is put back over them, and lends
none of its colour to the background filled in behind the mover. The
ground itself is in front of nothing.

**The frame's grain** is kept. A frame made into a night comes with its
sensor's noise in it, and this transform, placed after, averages that away
with whatever it smears and fills in a background that never had any: a
patch of clean picture in a grainy one, which is what tells a pasted smear
from a photographed one, a sensor's noise being laid over the whole
exposure. So the grain is measured before, in the finest diagonal detail
of the frame's smoothest blocks, where noise is all there and texture
mostly is not (as Donoho and Johnstone measure it), band of brightness by
band; and where a changed pixel's neighbourhood has less than its band,
fresh noise makes up the difference. A clean frame measures as clean and
its smears are left so.

Annotations are left as they are: a smeared car is the same car in the same
place, its box the box of where it was at the middle of the capture. What
the smear takes from its legibility is reported to
:class:`~surmentations.legibility.LabelLegibility`.

Not attempted: rotation and articulation (a walker's legs); a vehicle
turning, whose ends go different ways; movers the labels miss, and what
the labels give to a vehicle that is not one, a sign close in front of a
lorry; a shadow thrown far from its vehicle by a low sun; a mover growing
or shrinking as it comes or goes.

References:

* Jia, J. (2007). Single image motion deblurring using transparency. IEEE
  CVPR: a blurred object's transparency is the share of the exposure for
  which the background was uncovered.
* Liang, C.-K., Chang, L.-W., Chen, H. H. (2008). Analysis and compensation
  of rolling shutter effect. IEEE Transactions on Image Processing 17(8).
* Dubois, E., Sabri, S. (1984). Noise reduction in image sequences using
  motion-compensated temporal filtering. IEEE Transactions on
  Communications 32(7); Brailean, J. C., Kleihorst, R. P., Efstratiadis,
  S., Katsaggelos, A. K., Lagendijk, R. L. (1995). Noise reduction filters
  for dynamic image sequences: a review. Proceedings of the IEEE 83(9).
  The recursive filter and its switch on the frame difference.
* Solhusvik, J., et al. (2013). A comparison of high dynamic range CIS
  technologies for automotive applications. International Image Sensor
  Workshop: staggered, skimming, down-sampling and split-diode capture,
  the time between the two captures of each, and the ghosts that follow.
* Tursun, O. T., Akyuz, A. O., Erdem, A., Erdem, E. (2015). The state of
  the art in HDR deghosting: a survey and evaluation. Computer Graphics
  Forum 34(2): the kinds of ghost a merge of exposures shows.
* Donoho, D. L., Johnstone, I. M. (1994). Ideal spatial adaptation by
  wavelet shrinkage. Biometrika 81(3): a picture's noise read from its
  finest wavelet coefficients, where the picture itself is nearly absent.
"""

from __future__ import annotations

from typing import Annotated, Any, NamedTuple

import cv2
import numpy as np
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transforms_interface import BaseTransformInitSchema
from pydantic import AfterValidator, ConfigDict, Field

from surmentations.base import CameraTransform, first_frame, require_depth_provider, scene_of
from surmentations.depth.provider import SharedDepthProvider
from surmentations.diagnostics import record_draw
from surmentations.perception.labels import GROUND, SceneClass
from surmentations.perception.vehicles import VehicleView
from surmentations.utils.photometry import from_linear_unit, luminance, to_linear_unit

# A piece of the labels is a mover from this many pixels, and from this share
# of the frame; and no longer one past this share, which is a vehicle the
# camera is mounted in or a wall misread.
_MIN_PIXELS = 24
_MIN_AREA_SHARE = 5e-5
_MAX_AREA_SHARE = 0.25
# How far a vehicle's heading strays from the course read for it, as the
# standard deviation of a normal draw, in degrees: a change of lane off the
# line of a road, and twice that off a course read from its outline alone.
_HEADING_SPREAD_DEG = 4.0
_OUTLINE_SPREAD_FACTOR = 2.0
# A vehicle's length, width and height in metres by what the reader calls
# it; one it does not name is a car.
_VEHICLE_SIZE_M = {
    "car": (4.5, 1.8, 1.5),
    "van": (5.2, 2.0, 2.2),
    "truck": (9.0, 2.5, 3.4),
    "bus": (12.0, 2.55, 3.1),
    "motorcycle": (2.1, 0.8, 1.6),
}
# The reader is sure which end of a vehicle it sees from this difference
# between its two scores.
_FACING_SURE = 0.15
# An outline leans one way or the other from this correlation of its
# pixels' columns with their rows; under it the lean is a coin's.
_LEAN_SURE = 0.1
# The road's line through a vehicle is looked for along this many directions
# of the picture, a sample every so many pixels, as far as this many metres
# over the ground each way. It is the direction the road runs furthest in,
# where that is at least this many metres and this many times as far as it
# runs in the direction it runs least: less, and the vehicle is on a
# junction or a square and the road says nothing.
_ROAD_DIRECTIONS = 36
_ROAD_STEP_PX = 2.0
_ROAD_REACH_M = 120.0
_ROAD_MIN_M = 12.0
_ROAD_MIN_RATIO = 3.0
# Directions within this share of the furthest count as the road's, and
# their mean is its line.
_ROAD_PLATEAU = 0.9
# Gaps in the road's label up to this many pixels across are closed before
# it is followed: a lane line the labels gave to nothing, a pole across it.
_ROAD_GAP_PX = 9
# A thing that stands this share nearer the camera than a mover stays in
# front of it.
_AHEAD_MARGIN = 0.12
# A displacement under this many pixels moves nothing worth resampling.
_NEGLIGIBLE_PX = 0.3
# The longest displacement drawn, as a share of the frame's diagonal: past
# it the mover is a streak across the frame and its filled-in background a
# guess over most of the picture.
_MAX_SHIFT_SHARE = 0.12
# A piece of the vehicle label that fills less of its box than this is
# several vehicles run together.
_MIN_BOX_FILL = 0.5
# The noise filter is run over the frames back to the one whose share of
# the output has fallen to this, and over no more than this many.
_TRAIL_FLOOR = 0.03
_TRAIL_MAX_FRAMES = 16
# A WDR picture is tone mapped, which gives the long exposure more of the
# picture's range than its share of the scene's: the long capture clips at
# the picture's linear level ``ratio ** -compression``, with this the range
# the compression is drawn from. 1 is no tone mapping at all.
_WDR_TONE_COMPRESSION = (0.5, 1.0)
# The merge goes over from the long capture to the short one between this
# share of the clipping level and the level itself.
_WDR_KNEE_START = 0.8
# The noise filter compares frames over a square this many pixels across,
# so that one pixel's noise does not pass for motion.
_TRAIL_WINDOW_PX = 5
# A vehicle's shadow is looked for in the ground this share of its height
# below it and this share of its width beside it, and is the ground there
# darker than this share of the ground's brightness further off.
_SHADOW_REACH = (0.35, 0.15)
_SHADOW_DARKNESS = 0.7
# The frame's grain is measured on the finest diagonal detail of the square
# root of each channel: over blocks this many pixels across, in this many
# bands of brightness, as this percentile of a band's blocks where it has
# at least so many, times what that percentile falls short by on noise
# alone. It is put back where a window this many pixels across has less of
# it than its band, and left alone in a frame whose bands' median is under
# this, which is a clean one.
_GRAIN_KERNEL = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float32)
_GRAIN_BLOCK_PX = 8
_GRAIN_BANDS = 6
_GRAIN_MIN_BLOCKS = 16
_GRAIN_SMOOTHEST = 10.0
_GRAIN_SMOOTHEST_BIAS = 1.31
_GRAIN_WINDOW_PX = 7
_GRAIN_FLOOR = 0.008


class Mover(NamedTuple):
    """One moving thing: where it is, which pixels, and how fast across the picture.

    ``box`` is left, top, right, bottom in pixels, right and bottom
    exclusive; ``mask`` the pixels of that box that are the mover;
    ``velocity`` its speed across the picture, in pixels a second, as x and
    y; and ``depth_m`` its distance, which says what stands in front of it.
    """

    box: tuple[int, int, int, int]
    mask: np.ndarray
    velocity: tuple[float, float]
    #: How far off it stands, in metres; 0 where that is not known.
    depth_m: float = 0.0


def image_velocity(
    column: float,
    row: float,
    depth_m: float,
    speed_mps: float,
    heading_rad: float,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
) -> tuple[float, float]:
    """Pixels a second across the picture of a thing moving over level ground.

    The thing is seen at ``(column, row)``, ``depth_m`` out along the lens's
    axis. ``heading_rad`` is its course on the ground: 0 to the right
    across the view, a quarter turn straight away from the camera. The
    camera looks down by ``pitch_rad``. The derivative of the projection:
    ``x = f X / Z``, so ``dx/dt = f (Vx Z - X Vz) / Z^2``, and likewise y.
    """
    depth = max(depth_m, 1e-3)
    point_x = (column - centre[0]) / focal_px * depth
    point_y = (row - centre[1]) / focal_px * depth
    # Level ground in the camera's axes (x right, y down, z out): to the
    # right is x; away from the camera is z tipped up by the pitch.
    across, away = speed_mps * np.cos(heading_rad), speed_mps * np.sin(heading_rad)
    velocity = (across, -away * np.sin(pitch_rad), away * np.cos(pitch_rad))
    return (
        float(focal_px * (velocity[0] * depth - point_x * velocity[2]) / depth**2),
        float(focal_px * (velocity[1] * depth - point_y * velocity[2]) / depth**2),
    )


def ground_point(
    column: np.ndarray | float,
    row: np.ndarray | float,
    drop_m: float,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Where on level ground ``drop_m`` below the camera a pixel's ray lands.

    As metres across the view and metres away from the camera. A pixel on
    the horizon or over it lands nowhere, and is given a place further off
    than any road goes.
    """
    x = (np.asarray(column, dtype=np.float64) - centre[0]) / focal_px
    y = (np.asarray(row, dtype=np.float64) - centre[1]) / focal_px
    # The ray is (x, y, 1); down is (0, cos pitch, sin pitch).
    reach = drop_m / np.maximum(y * np.cos(pitch_rad) + np.sin(pitch_rad), 1e-6)
    return reach * x, reach * (np.cos(pitch_rad) - y * np.sin(pitch_rad))


def line_of_sight(
    column: float,
    row: float,
    depth_m: float,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
) -> tuple[float, float]:
    """The heading on the ground of the camera's sight of a thing, and how steeply down.

    Both in radians: the heading as :func:`image_velocity` takes one, a
    quarter turn for a thing straight ahead; the steepness as the angle of
    the ray under the level.
    """
    depth = max(depth_m, 1e-3)
    x = (column - centre[0]) / focal_px * depth
    y = (row - centre[1]) / focal_px * depth
    away = depth * np.cos(pitch_rad) - y * np.sin(pitch_rad)
    down = y * np.cos(pitch_rad) + depth * np.sin(pitch_rad)
    return float(np.arctan2(away, x)), float(np.arcsin(down / np.sqrt(x * x + y * y + depth**2)))


def viewing_angle(
    aspect: float, elevation_rad: float, size_m: tuple[float, float, float] = (4.5, 1.8, 1.5)
) -> float:
    """How far off its own length a vehicle is seen, from the shape of its box.

    A box ``size_m`` long, wide and high, seen from ``elevation_rad`` over
    the level and ``angle`` off its length, is ``width cos + length sin``
    across the picture and ``height cos(elevation) + (length cos + width
    sin) sin(elevation)`` up it: end-on it is narrow, and tall by as much of
    its roof as the camera looks down on; side-on it is wide. Returns the
    angle, 0 to a quarter turn in radians, whose box is nearest ``aspect``,
    the width of the vehicle's over its height. Which side of the line of
    sight it lies to, the aspect does not say.
    """
    length, width, height = size_m
    angles = np.linspace(0.0, np.pi / 2.0, 91)
    wide = width * np.cos(angles) + length * np.sin(angles)
    high = height * np.cos(elevation_rad) + (
        length * np.cos(angles) + width * np.sin(angles)
    ) * abs(np.sin(elevation_rad))
    return float(angles[int(np.argmin(np.abs(wide / high - aspect)))])


def road_course(
    passable: np.ndarray,
    foot: tuple[float, float],
    drop_m: float,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
) -> float | None:
    """The direction across the picture of the road's line through ``foot``.

    ``passable`` says which pixels are road or stand on it. From the foot,
    a vehicle's point on the ground ``drop_m`` below the camera, the road
    is followed both ways along each of a fan of directions to where it
    ends, and each way's length taken over the ground and not the picture:
    a road is long along itself and a few lanes across, however the
    perspective draws it. Returns the direction it is longest in, as
    radians from the picture's x towards its y, 0 to a half turn; or
    ``None`` where no direction stands out, which is a junction, a square
    or a road too short in the picture to say.
    """
    height, width = passable.shape
    angles = np.arange(_ROAD_DIRECTIONS) * (np.pi / _ROAD_DIRECTIONS)
    steps = np.arange(1, int(np.hypot(height, width) / _ROAD_STEP_PX) + 1) * _ROAD_STEP_PX
    start = ground_point(foot[0], foot[1], drop_m, focal_px, pitch_rad, centre)
    lengths = np.zeros(_ROAD_DIRECTIONS)
    each = np.arange(_ROAD_DIRECTIONS)
    for way in (1.0, -1.0):
        columns = foot[0] + way * np.cos(angles)[:, None] * steps[None, :]
        rows = foot[1] + way * np.sin(angles)[:, None] * steps[None, :]
        inside = (columns >= 0) & (columns <= width - 1) & (rows >= 0) & (rows <= height - 1)
        on = np.zeros(inside.shape, dtype=bool)
        on[inside] = passable[
            np.rint(rows[inside]).astype(np.intp), np.rint(columns[inside]).astype(np.intp)
        ]
        # The last sample before the road first ends, or none.
        last = np.where(on.all(axis=1), on.shape[1], (~on).argmax(axis=1)) - 1
        end = np.maximum(last, 0)
        across, away = ground_point(
            columns[each, end], rows[each, end], drop_m, focal_px, pitch_rad, centre
        )
        reached = np.minimum(np.hypot(across - start[0], away - start[1]), _ROAD_REACH_M)
        lengths += np.where(last < 0, 0.0, reached)
    longest = float(lengths.max())
    if longest < _ROAD_MIN_M or longest < _ROAD_MIN_RATIO * float(lengths.min()):
        return None
    # The mean of the directions that reach nearly as far, as directions
    # and not as angles: a half turn apart is the same line.
    along = lengths >= _ROAD_PLATEAU * longest
    mean = 0.5 * np.arctan2(np.sin(2.0 * angles[along]).sum(), np.cos(2.0 * angles[along]).sum())
    return float(mean % np.pi)


def course_on_ground(
    direction_rad: float,
    column: float,
    row: float,
    depth_m: float,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
) -> float | None:
    """The heading on the ground that moves a thing across the picture along ``direction_rad``.

    The inverse of :func:`image_velocity` as far as direction goes: that
    function is linear in the velocity over the ground, so two headings'
    worth of it is a matrix, and the heading wanted is what it turns back
    into the direction. One of the two a half turn apart; ``None`` where
    the ground is seen edge-on and every heading moves the same way.
    """
    aside = image_velocity(column, row, depth_m, 1.0, 0.0, focal_px, pitch_rad, centre)
    ahead = image_velocity(column, row, depth_m, 1.0, np.pi / 2.0, focal_px, pitch_rad, centre)
    matrix = np.array([[aside[0], ahead[0]], [aside[1], ahead[1]]])
    if abs(float(np.linalg.det(matrix))) < 1e-9 * max(float(np.abs(matrix).max()), 1e-9) ** 2:
        return None
    across, away = np.linalg.solve(matrix, [np.cos(direction_rad), np.sin(direction_rad)])
    return float(np.arctan2(away, across))


def time_kernel(
    samples: list[tuple[float, float, float]],
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """A kernel that puts a layer at each of ``samples``, weighted.

    Each sample is a displacement in pixels, x then y, and a weight; a
    displacement between pixels is shared among the four round it. Returns
    the kernel for :func:`cv2.filter2D` and its anchor, or ``None`` where
    there is nothing to put. The weights are used as given, not normalised.
    """
    if not samples:
        return None
    reach = int(np.ceil(max(max(abs(dx), abs(dy)) for dx, dy, _ in samples))) + 1
    size = 2 * reach + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    for dx, dy, weight in samples:
        # `filter2D` correlates: a tap at +1 reads the pixel to the right,
        # which moves the picture left. A displacement goes in mirrored.
        x, y = reach - dx, reach - dy
        left, top = int(np.floor(x)), int(np.floor(y))
        share_x, share_y = x - left, y - top
        for row, column, share in (
            (top, left, (1 - share_x) * (1 - share_y)),
            (top, left + 1, share_x * (1 - share_y)),
            (top + 1, left, (1 - share_x) * share_y),
            (top + 1, left + 1, share_x * share_y),
        ):
            if share > 0.0:
                kernel[row, column] += weight * share
    return kernel, (reach, reach)


def exposure_samples(
    shift: tuple[float, float], offset: tuple[float, float] = (0.0, 0.0), weight: float = 1.0
) -> list[tuple[float, float, float]]:
    """A mover's places over one exposure: a line ``shift`` long about ``offset``.

    Evenly weighted, since a shutter is open or shut, and half a pixel
    apart at most.
    """
    length = float(np.hypot(*shift))
    count = max(1, int(np.ceil(2.0 * length)) + 1)
    places = np.linspace(-0.5, 0.5, count) if count > 1 else np.zeros(1)
    return [
        (offset[0] + place * shift[0], offset[1] + place * shift[1], weight / count)
        for place in places
    ]


def fill_behind(
    region: np.ndarray, hole: np.ndarray, sigma: float, ignore: np.ndarray | None = None
) -> np.ndarray:
    """``region`` with the pixels of ``hole`` filled in from those round it.

    Each filled pixel is the average of the pixels outside the hole near
    it, nearer ones counting more: a blur of the picture with the hole
    left out, over a blur of what was left in. Smooth, with no edge where
    the hole's was. Deep inside a hole wider than the blur a wider blur
    answers, and where nothing answers the region's own mean outside.
    Pixels of ``ignore`` are left as they are and lend nothing: what
    stands in front of a mover is not what was behind it.
    """
    if not hole.any():
        return region
    lends = ~hole if ignore is None else ~(hole | ignore)
    # What fills a hole is smooth by construction, so it is worked out on a
    # grid coarse enough to give the blur three samples to its sigma, and
    # enlarged: a wide blur of the whole region at its own size was most of
    # this transform's time.
    step = max(1, int(sigma / 3.0))
    height, width = hole.shape
    small_size = (max(1, -(-width // step)), max(1, -(-height // step)))
    keep = cv2.resize(lends.astype(np.float32), small_size, interpolation=cv2.INTER_AREA).reshape(
        small_size[1], small_size[0]
    )
    kept = cv2.resize(region * lends[..., None], small_size, interpolation=cv2.INTER_AREA).reshape(
        small_size[1], small_size[0], 3
    )
    colour = np.zeros_like(kept)
    known = np.zeros(keep.shape, dtype=bool)
    for spread in (sigma / step, 4.0 * sigma / step):
        weight = cv2.GaussianBlur(keep, (0, 0), spread)
        gathered = cv2.GaussianBlur(kept, (0, 0), spread)
        found = ~known & (weight > 1e-3)
        colour[found] = gathered[found] / weight[found, None]
        known |= found
        if known.all():
            break
    if not known.all():
        outside = keep > 0.5
        colour[~known] = kept[outside].mean(axis=0) if outside.any() else region.mean(axis=(0, 1))
    filled = region.copy()
    behind = cv2.resize(colour, (width, height), interpolation=cv2.INTER_LINEAR)
    filled[hole] = behind.reshape(height, width, 3)[hole]
    return filled


def _among(labels: np.ndarray, classes: tuple[SceneClass, ...]) -> np.ndarray:
    """Which pixels of ``labels`` are one of ``classes``: a table looked up, not a search."""
    table = np.zeros(max(int(labels.max()) + 1, len(SceneClass)), dtype=bool)
    table[[int(one) for one in classes]] = True
    found: np.ndarray = table[labels]
    return found


def _pieces(mask: np.ndarray) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """The connected pieces of ``mask``: each one's box and its pixels of that box."""
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    found = []
    for index in range(1, count):
        left, top, box_w, box_h = (int(value) for value in stats[index][:4])
        found.append(
            (
                (left, top, left + box_w, top + box_h),
                pieces[top : top + box_h, left : left + box_w] == index,
            )
        )
    return found


def _temporal_filter(
    frames: list[np.ndarray], state: np.ndarray, weight: float, threshold: float
) -> np.ndarray:
    """A motion-adaptive recursive noise filter run over ``frames``, oldest first.

    ``state`` is its output before the first of them, the scene with
    nothing moving in it. Each frame is mixed with the output so far,
    ``weight`` of the old, less where the two differ: by a Gaussian of
    their difference in brightness over ``threshold``. Brightness is
    compared as its square root, about as a camera compares it after gamma
    and as noise is even in, and the difference is averaged over a few
    pixels round each, as a motion detector's is: its size, whichever way
    it goes, so that an edge with a brighter thing on one side of it and a
    darker on the other is the motion it is and not the stillness the two
    would cancel to. Returns the output after the last frame.
    """
    out = state
    for frame in frames:
        difference = np.abs(
            np.sqrt(np.maximum(luminance(frame), 0.0)) - np.sqrt(np.maximum(luminance(out), 0.0))
        )
        difference = cv2.blur(difference, (_TRAIL_WINDOW_PX, _TRAIL_WINDOW_PX))
        still = np.exp(-((difference / threshold) ** 2)) * np.float32(weight)
        out = frame + still[..., None] * (out - frame)
    return out


def _put_mover(
    out: np.ndarray,
    linear: np.ndarray,
    mover: Mover,
    limit: float,
    exposure_s: float,
    trail_weight: float,
    trail_threshold: float,
    frame_s: float,
    wdr_ratio: float,
    wdr_knee: float,
    readout_s: float,
    standing: np.ndarray | None = None,
    depth_m: np.ndarray | None = None,
    touched: np.ndarray | None = None,
) -> None:
    """Write into ``out`` the part of ``linear`` one mover's motion changes.

    The mover is lifted off a filled-in background, leant as the rolling
    shutter leans it, and put back as each stage shows it: over the
    exposure, or the two exposures of a WDR pair, and through the noise
    filter's frames. ``limit`` is the longest path, in pixels, the noise
    filter is followed back over; ``wdr_ratio`` is 0 for a single exposure.
    ``standing`` says which pixels are things that stand on the ground and
    ``depth_m`` how far each is: those nearer than the mover stay in front
    of it, and lend nothing to what is filled in behind it. The pixels
    written are marked in ``touched``, where one is given.
    """
    height, width = linear.shape[:2]
    vx, vy = mover.velocity
    shift = (vx * exposure_s, vy * exposure_s)
    # The frames the noise filter has seen on the way to this one,
    # as far back as they still count and the mover was in reach.
    frames_back = 0
    if trail_weight > 0.0:
        frames_back = min(
            _TRAIL_MAX_FRAMES,
            int(np.ceil(np.log(_TRAIL_FLOOR) / np.log(max(trail_weight, 1e-6)))),
            int(2.0 * limit / max(float(np.hypot(vx, vy)) * frame_s, 1e-6)),
        )
    left, top, right, bottom = mover.box
    # How far the readout leans the mover: its travel in the time its own
    # rows take to read, half of it either side of its middle row.
    lean = (bottom - top) / height * readout_s
    reach = (
        int(np.ceil(max(abs(vx), abs(vy)) * (exposure_s + frames_back * frame_s + 0.5 * lean))) + 3
    )
    x0, y0 = max(0, left - reach), max(0, top - reach)
    x1, y1 = min(width, right + reach), min(height, bottom + reach)
    region = linear[y0:y1, x0:x1]
    cover = np.zeros(region.shape[:2], dtype=np.float32)
    cover[top - y0 : bottom - y0, left - x0 : right - x0] = mover.mask
    # The layer is the mask and a pixel round it, where the labels' edge
    # leaves a rim of the mover, its own edge softened so that it is not a
    # cut-out; the hole is that and a pixel more, all the layer touches.
    alpha: np.ndarray = cv2.GaussianBlur(cv2.dilate(cover, np.ones((3, 3), np.uint8)), (0, 0), 0.6)
    hole = cv2.dilate(alpha, np.ones((3, 3), np.uint8)) > 0.02
    ahead = None
    if standing is not None and depth_m is not None and mover.depth_m > 0.0:
        ahead = (
            standing[y0:y1, x0:x1]
            & (depth_m[y0:y1, x0:x1] < (1.0 - _AHEAD_MARGIN) * mover.depth_m)
            & ~hole
        )
        if not ahead.any():
            ahead = None
    smear = float(np.hypot(*shift))
    behind = fill_behind(region, hole, max(2.0, 0.5 * smear + 2.0), ahead)
    layer = region * alpha[..., None]
    per_row = (vx * readout_s / height, vy * readout_s / height)
    if max(abs(per_row[0]), abs(per_row[1])) * (bottom - top) >= _NEGLIGIBLE_PX:
        # Each row displaced by the mover's travel since its middle row was
        # read: a shear across, a stretch or a squeeze along.
        middle = 0.5 * (top + bottom - 1) - y0
        lean_by = np.array(
            [[1.0, per_row[0], -per_row[0] * middle], [0.0, 1.0 + per_row[1], -per_row[1] * middle]]
        )
        leant = (region.shape[1], region.shape[0])
        alpha = cv2.warpAffine(alpha, lean_by, leant, flags=cv2.INTER_LINEAR)
        layer = cv2.warpAffine(layer, lean_by, leant, flags=cv2.INTER_LINEAR)

    size = (region.shape[1], region.shape[0])
    spread: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def at(offset: tuple[float, float], share: float = 1.0) -> np.ndarray:
        """The region with the mover ``offset`` from where it is, over ``share`` of the exposure.

        The mover is spread along its path once for each length of
        exposure, and moved to each place it is wanted at: a filter over
        the region for every frame of a noise filter's memory is the same
        picture at many times the cost.
        """
        if share not in spread:
            kernel = time_kernel(exposure_samples((shift[0] * share, shift[1] * share)))
            assert kernel is not None
            taps, anchor = kernel
            spread[share] = (
                cv2.filter2D(alpha, -1, taps, anchor=anchor, borderType=cv2.BORDER_CONSTANT),
                cv2.filter2D(layer, -1, taps, anchor=anchor, borderType=cv2.BORDER_CONSTANT),
            )
        cover_now, light_now = spread[share]
        if abs(offset[0]) > 1e-3 or abs(offset[1]) > 1e-3:
            move = np.array([[1.0, 0.0, offset[0]], [0.0, 1.0, offset[1]]])
            cover_now = cv2.warpAffine(cover_now, move, size, flags=cv2.INTER_LINEAR)
            light_now = cv2.warpAffine(light_now, move, size, flags=cv2.INTER_LINEAR)
        shown: np.ndarray = light_now + (1.0 - cover_now)[..., None] * behind
        return shown

    def captured(offset: tuple[float, float]) -> np.ndarray:
        """One frame off the sensor, with the mover ``offset`` from where it is."""
        if wdr_ratio <= 0.0:
            return at(offset)
        # The long exposure, then the short: their middles half their sum
        # apart, either side of the moment the frame stands for.
        apart = 0.5 * exposure_s * (1.0 + 1.0 / wdr_ratio)
        long = at((offset[0] - 0.5 * vx * apart, offset[1] - 0.5 * vy * apart))
        short = at((offset[0] + 0.5 * vx * apart, offset[1] + 0.5 * vy * apart), 1.0 / wdr_ratio)
        # Channel by channel, as a sensor decides it: the long capture up
        # to where it clips, the short one above.
        over = np.clip((long / wdr_knee - _WDR_KNEE_START) / (1.0 - _WDR_KNEE_START), 0.0, 1.0)
        over = over * over * (3.0 - 2.0 * over)
        merged: np.ndarray = long + over * (short - long)
        return merged

    frame = captured((0.0, 0.0))
    if frames_back > 0:
        frame = _temporal_filter(
            [
                captured((-back * vx * frame_s, -back * vy * frame_s))
                for back in range(frames_back, 0, -1)
            ]
            + [frame],
            behind,
            trail_weight,
            trail_threshold,
        )
    if ahead is not None:
        # What stands nearer than the mover is in front of all of this, its
        # edge as soft as the picture's own.
        front: np.ndarray = cv2.GaussianBlur(ahead.astype(np.float32), (0, 0), 0.6)
        frame = frame + front[..., None] * (region - frame)
    # Only where the mover changed the region: the rest is the
    # frame's own, other movers with it.
    changed = np.abs(frame - region).max(axis=-1) > 1e-4
    target = out[y0:y1, x0:x1]
    target[changed] = frame[changed]
    if touched is not None:
        touched[y0:y1, x0:x1] |= changed


def with_contact_shadow(
    box: tuple[int, int, int, int], mask: np.ndarray, ground: np.ndarray, brightness: np.ndarray
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """A vehicle's box and mask, grown to take in the shadow under and beside it.

    ``ground`` says which pixels of the frame are ground and ``brightness``
    how bright each is. The shadow is the ground within a third of the
    vehicle's height below it and a seventh of its width beside it that is
    darker than seven tenths of the ground's median brightness in a band
    as wide again further out. Returns the box and mask unchanged where
    there is no such ground.
    """
    height, width = ground.shape
    left, top, right, bottom = box
    down = max(2, round(_SHADOW_REACH[0] * (bottom - top)))
    aside = max(2, round(_SHADOW_REACH[1] * (right - left)))
    x0, x1 = max(0, left - 2 * aside), min(width, right + 2 * aside)
    y0, y1 = max(0, top), min(height, bottom + 2 * down)
    own = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    own[top - y0 : bottom - y0, left - x0 : right - x0] = mask
    # Downwards and to both sides: a pixel takes in what is above it in the
    # kernel, so the kernel's anchor is its bottom row.
    near = cv2.dilate(own, np.ones((down + 1, 2 * aside + 1), np.uint8), anchor=(aside, down))
    far = cv2.dilate(
        own, np.ones((2 * down + 1, 4 * aside + 1), np.uint8), anchor=(2 * aside, 2 * down)
    )
    floor = ground[y0:y1, x0:x1]
    level = brightness[y0:y1, x0:x1]
    beyond = (far > 0) & (near == 0) & floor
    if int(beyond.sum()) < 8:
        return box, mask
    shadow = (near > 0) & (own == 0) & floor & (level < _SHADOW_DARKNESS * np.median(level[beyond]))
    if not shadow.any():
        return box, mask
    grown = (own > 0) | shadow
    rows, columns = np.nonzero(grown)
    new_box = (
        x0 + int(columns.min()), y0 + int(rows.min()),
        x0 + int(columns.max()) + 1, y0 + int(rows.max()) + 1,
    )  # fmt: skip
    return new_box, grown[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def vehicle_course(
    box: tuple[int, int, int, int],
    mask: np.ndarray,
    depth_m: float,
    size_m: tuple[float, float, float],
    passable: np.ndarray | None,
    focal_px: float,
    pitch_rad: float,
    centre: tuple[float, float],
    lean_right: bool,
) -> tuple[float, float, bool]:
    """The line a vehicle travels along, as a heading on the ground, and the camera's sight of it.

    Read off the road where ``passable`` is given, the pixels that are
    road or stand on it: a vehicle goes where its road does
    (:func:`road_course`). Otherwise, or where the road has no one line,
    off the vehicle's own outline: how far its length lies off the line of
    sight from the shape of its box (:func:`viewing_angle`), and to which
    side from the way its outline leans, the far end of a vehicle seen
    from above being the higher in the picture; ``lean_right`` settles it
    for an outline that leans neither way. Returns the heading, one of the
    two a half turn apart; the heading of the line of sight; and whether
    the road gave it.
    """
    left, top, right, bottom = box
    rows, columns = np.nonzero(mask)
    column, row = left + float(columns.mean()), top + float(rows.mean())
    sight, elevation = line_of_sight(column, row, depth_m, focal_px, pitch_rad, centre)
    if passable is not None:
        lowest = int(rows.max())
        foot = (left + float(columns[rows == lowest].mean()), float(top + lowest))
        drop = depth_m * ((foot[1] - centre[1]) / focal_px * np.cos(pitch_rad) + np.sin(pitch_rad))
        if drop > 0.3:
            direction = road_course(passable, foot, float(drop), focal_px, pitch_rad, centre)
            if direction is not None:
                course = course_on_ground(
                    direction, column, row, depth_m, focal_px, pitch_rad, centre
                )
                if course is not None:
                    return course, sight, True
    angle = viewing_angle((right - left) / max(bottom - top, 1), elevation, size_m)
    across, down = columns - columns.mean(), rows - rows.mean()
    scale = float(np.sqrt((across * across).mean() * (down * down).mean()))
    lean = float((across * down).mean()) / scale if scale > 1e-9 else 0.0
    if abs(lean) >= _LEAN_SURE:
        # Rows count downwards: an outline higher on its right has its far
        # end there, seen from above, and its near end there from below.
        lean_right = (lean < 0.0) == (elevation >= 0.0)
    return (sight - angle if lean_right else sight + angle), sight, False


def _finest(root: np.ndarray) -> np.ndarray:
    """The finest diagonal detail of ``root``: each pixel against its three neighbours.

    The top band of a wavelet transform, ``(a - b - c + d) / 2`` over each
    two by two: white noise comes through at its own strength, and a
    picture's edges and texture, which are smooth along themselves, mostly
    do not (Donoho and Johnstone 1994 measure noise there for that reason).
    """
    finest: np.ndarray = cv2.filter2D(root, -1, _GRAIN_KERNEL, anchor=(0, 0))
    return finest


def grain_levels(root: np.ndarray) -> tuple[np.ndarray, float]:
    """How much grain a frame has, by channel and brightness, and how far its channels share it.

    ``root`` is the frame as the square root of linear light, in which a
    sensor's noise is about as strong in the shadows as in the lights and
    never stronger in the lights. The grain is looked for in its finest
    diagonal detail (as :func:`_finest`, at every other two by two of
    pixels), block by block, and taken for each
    band of brightness from the smoothest tenth of its blocks, which in a
    noisy frame are as noisy as the rest and in a clean one are a wall or
    a road and not the trees; and a band is given no more than the band
    darker than it, texture being what would make it so. Returns the
    noise's standard deviation for each channel in each of
    :data:`_GRAIN_BANDS` bands, ``(3, bands)``, and the correlation of the
    three channels' detail, 0 to 1: about 0 for a colour sensor's grain
    and 1 for an infrared picture's, which is one grain in three channels.
    """
    # Every other two by two, none shared, which is all a measure needs
    # and a sixteenth of the sums of a filter over the frame.
    high = root.shape[0] // _GRAIN_BLOCK_PX * _GRAIN_BLOCK_PX
    wide = root.shape[1] // _GRAIN_BLOCK_PX * _GRAIN_BLOCK_PX
    if high == 0 or wide == 0:
        return np.zeros((3, _GRAIN_BANDS)), 0.0
    corner = root[0:high:2, 0:wide:2]
    fine = 0.5 * (
        corner - root[0:high:2, 1:wide:2] - root[1:high:2, 0:wide:2] + root[1:high:2, 1:wide:2]
    )
    # A block's mean, of the detail's square and of the picture: an area
    # resize is that, and several times quicker than the sum written out.
    blocks = (wide // _GRAIN_BLOCK_PX, high // _GRAIN_BLOCK_PX)
    power: np.ndarray = cv2.resize(fine * fine, blocks, interpolation=cv2.INTER_AREA)
    level: np.ndarray = cv2.resize(
        np.ascontiguousarray(corner), blocks, interpolation=cv2.INTER_AREA
    )
    levels = np.full((3, _GRAIN_BANDS), np.nan)
    for channel in range(3):
        band = np.clip((level[..., channel] * _GRAIN_BANDS).astype(np.intp), 0, _GRAIN_BANDS - 1)
        size = np.sqrt(np.maximum(power[..., channel], 0.0))
        for index in range(_GRAIN_BANDS):
            of_band = size[band == index]
            if of_band.size >= _GRAIN_MIN_BLOCKS:
                levels[channel, index] = _GRAIN_SMOOTHEST_BIAS * float(
                    np.percentile(of_band, _GRAIN_SMOOTHEST)
                )
        known = np.flatnonzero(~np.isnan(levels[channel]))
        levels[channel] = (
            np.interp(np.arange(_GRAIN_BANDS), known, levels[channel, known]) if known.size else 0.0
        )
    falling: np.ndarray = np.minimum.accumulate(levels, axis=1)
    sample = fine[::2, ::2].reshape(-1, 3)
    shared = 0.0
    if float(sample.std(axis=0).min()) > 1e-9:
        together = np.corrcoef(sample, rowvar=False)
        shared = float(np.clip((together[0, 1] + together[0, 2] + together[1, 2]) / 3.0, 0.0, 1.0))
    return falling, shared


def restore_grain(out: np.ndarray, before: np.ndarray, changed: np.ndarray, seed: int) -> None:
    """Give the ``changed`` pixels of ``out`` the grain ``before`` has.

    Both are frames in linear light, ``out`` changed in place. A night
    frame reaches this transform with its sensor's noise in it, and a
    smear averages that away with the mover it smears, as what is filled
    in behind a mover has none: patches of clean picture in a grainy one,
    where a sensor's noise is laid over the whole exposure, smear and all.
    So the grain is measured on ``before`` (:func:`grain_levels`), and
    where a changed pixel's neighbourhood has less than its brightness
    should, fresh noise makes up the difference. A frame with no grain to
    speak of is left as it is: a sharp clean one has texture enough to
    read as a little, and a smear in it is clean.
    """
    if not changed.any():
        return
    levels, shared = grain_levels(np.sqrt(np.maximum(before, 0.0)))
    if float(np.median(levels)) < _GRAIN_FLOOR:
        return
    centres = (np.arange(_GRAIN_BANDS) + 0.5) / _GRAIN_BANDS
    rng = np.random.default_rng(seed)
    pad = _GRAIN_WINDOW_PX
    # Piece by piece of what changed: the movers of a frame are a small
    # part of it, and the box round all of them is most of it.
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8
    )
    for index in range(1, count):
        left, top, wide, high = (int(value) for value in stats[index][:4])
        y0, y1 = max(0, top - pad), min(out.shape[0], top + high + pad)
        x0, x1 = max(0, left - pad), min(out.shape[1], left + wide + pad)
        root = np.sqrt(np.maximum(out[y0:y1, x0:x1], 0.0))
        fine = _finest(root)
        has: np.ndarray = cv2.blur(fine * fine, (_GRAIN_WINDOW_PX, _GRAIN_WINDOW_PX))
        wants = np.stack(
            [np.interp(root[..., channel], centres, levels[channel]) for channel in range(3)],
            axis=-1,
        )
        short = np.sqrt(np.maximum(wants**2 - has, 0.0))
        own = rng.standard_normal(root.shape, dtype=np.float32)
        one = rng.standard_normal(root.shape[:2], dtype=np.float32)[..., None]
        noise = np.sqrt(shared) * one + np.sqrt(1.0 - shared) * own
        # Only the changed pixels, their edge softened: the rest has its grain.
        where: np.ndarray = cv2.GaussianBlur(changed[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.0)
        grained = np.maximum(root + (noise * short * where[..., None]).astype(np.float32), 0.0)
        out[y0:y1, x0:x1] = grained * grained


class SubjectMotion(CameraTransform):
    """Moving vehicles and people as a slow shutter, a noise filter and a WDR sensor show them.

    Needs a ``depth_provider`` with a label estimator: the movers are the
    pieces of the scene it labels vehicle or person. A frame with none
    comes back unchanged, so this transform can do nothing with ``p=1``.

    Args:
        depth_provider: one shared provider, with labels.
        moving_share_range: the share of the frame's vehicles and people
            that are moving, drawn per call. The rest are parked or
            standing, and untouched.
        vehicle_speed_range_mps: a moving vehicle's speed, in metres a
            second, drawn for each. 14 is 50 km/h.
        pedestrian_speed_range_mps: a moving person's.
        exposure_time_range_s: how long the shutter is open, drawn per call
            on a log scale. A daylit frame's is under a hundredth of a
            second and smears nothing; a night camera's slow shutter is a
            twenty-fifth to a twelfth.
        trail_probability: chance the frame has been through a temporal
            noise filter, which leaves each mover's echoes behind it.
        trail_weight_range: with one, the share of each output frame that
            is the output before it where nothing moved, drawn per call:
            0.5 remembers two or three frames, 0.85 a dozen.
        trail_threshold_range: the difference in brightness the filter
            takes for motion and stops averaging across, as a difference of
            square roots of linear luminance (near enough, of code values
            over 255), drawn per call. A mover that differs from what is
            behind it by less than this trails; one that differs by twice
            it does not. Cameras raise it with the gain, so a night
            picture's is several times a day picture's.
        frame_rate_range_hz: the stream's frame rate, drawn per call: the
            frames the filter remembers are one frame's travel apart.
        wdr_probability: chance the frame is a two-exposure WDR picture of
            the staggered kind, which shows a mover where each capture
            found it.
        wdr_exposure_ratio_range: with one, how many times longer the long
            exposure is than the short, drawn per call on a log scale. The
            long one is the exposure drawn above, the two are half their
            sum apart, and the long capture clips sooner the higher the
            ratio: 4 for a little more range, 16 to 32 for a doorway
            against the sun.
        readout_time_range_s: how long the rolling shutter takes to read
            the frame, drawn per call. A mover leans by its travel in the
            share of that its own rows take.
        horizontal_fov_range_deg: field of view, drawn per call. Where the
            scene's is known it is used in its place.
        camera_pitch_range_deg: how far the camera looks down, likewise.

    Targets:
        image

    Image types:
        uint8, float32
    """

    class InitSchema(BaseTransformInitSchema):
        """The arguments of ``SubjectMotion`` as Albumentations validates them: each
        range ordered low to high and within the bounds given here.
        """

        model_config = ConfigDict(arbitrary_types_allowed=True)

        depth_provider: SharedDepthProvider
        moving_share_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]
        vehicle_speed_range_mps: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 70.0)),
        ]
        pedestrian_speed_range_mps: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 12.0)),
        ]
        exposure_time_range_s: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1e-5, 1.0)),
        ]
        trail_probability: float = Field(ge=0.0, le=1.0)
        trail_weight_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 0.97)),
        ]
        trail_threshold_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.005, 1.0)),
        ]
        frame_rate_range_hz: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1.0, 120.0)),
        ]
        wdr_probability: float = Field(ge=0.0, le=1.0)
        wdr_exposure_ratio_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1.5, 256.0)),
        ]
        readout_time_range_s: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 0.1)),
        ]
        horizontal_fov_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(2.0, 150.0)),
        ]
        camera_pitch_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(-10.0, 90.0)),
        ]

    def __init__(
        self,
        depth_provider: SharedDepthProvider,
        moving_share_range: tuple[float, float] = (0.4, 1.0),
        vehicle_speed_range_mps: tuple[float, float] = (3.0, 17.0),
        pedestrian_speed_range_mps: tuple[float, float] = (0.7, 2.2),
        exposure_time_range_s: tuple[float, float] = (1.0 / 100.0, 1.0 / 12.0),
        trail_probability: float = 0.35,
        trail_weight_range: tuple[float, float] = (0.4, 0.85),
        trail_threshold_range: tuple[float, float] = (0.06, 0.25),
        frame_rate_range_hz: tuple[float, float] = (12.0, 30.0),
        wdr_probability: float = 0.25,
        wdr_exposure_ratio_range: tuple[float, float] = (4.0, 32.0),
        readout_time_range_s: tuple[float, float] = (0.005, 0.033),
        horizontal_fov_range_deg: tuple[float, float] = (60.0, 100.0),
        camera_pitch_range_deg: tuple[float, float] = (5.0, 35.0),
        p: float = 0.5,
    ):
        """Store the provider and the ranges; each is described in the class docstring."""
        super().__init__(p=p)
        require_depth_provider(depth_provider, cls_name=type(self).__name__)
        self.depth_provider = depth_provider
        self.moving_share_range = moving_share_range
        self.vehicle_speed_range_mps = vehicle_speed_range_mps
        self.pedestrian_speed_range_mps = pedestrian_speed_range_mps
        self.exposure_time_range_s = exposure_time_range_s
        self.trail_probability = trail_probability
        self.trail_weight_range = trail_weight_range
        self.trail_threshold_range = trail_threshold_range
        self.frame_rate_range_hz = frame_rate_range_hz
        self.wdr_probability = wdr_probability
        self.wdr_exposure_ratio_range = wdr_exposure_ratio_range
        self.readout_time_range_s = readout_time_range_s
        self.horizontal_fov_range_deg = horizontal_fov_range_deg
        self.camera_pitch_range_deg = camera_pitch_range_deg

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Draw the camera's timing, find the movers and draw each one's motion.

        Returns ``movers``, each with its box, its mask and its velocity in
        pixels a second; the ``exposure_s``; the noise filter's
        ``trail_weight`` (0 for none), ``trail_threshold`` and ``frame_s``,
        which is no shorter than the capture it follows; the WDR pair's
        ``wdr_ratio`` (0 for a single exposure) and the level its long
        capture clips at, ``wdr_knee``; the rolling shutter's
        ``readout_s``; which pixels are things ``standing`` on the ground
        and the scene's ``depth_m``, for what is in front of a mover; and
        the ``grain_seed`` of the noise put back where a smear took it.
        """
        height, width = params["shape"][:2]
        low, high = (float(np.log(bound)) for bound in self.exposure_time_range_s)
        exposure = float(np.exp(self.py_random.uniform(low, high)))
        trail = self.py_random.random() < self.trail_probability
        trail_weight = self.py_random.uniform(*self.trail_weight_range) if trail else 0.0
        trail_threshold = self.py_random.uniform(*self.trail_threshold_range)
        frame_s = 1.0 / self.py_random.uniform(*self.frame_rate_range_hz)
        wdr = self.py_random.random() < self.wdr_probability
        low, high = (float(np.log(bound)) for bound in self.wdr_exposure_ratio_range)
        ratio = float(np.exp(self.py_random.uniform(low, high)))
        wdr_knee = ratio ** -self.py_random.uniform(*_WDR_TONE_COMPRESSION)
        wdr_ratio = ratio if wdr else 0.0
        readout = self.py_random.uniform(*self.readout_time_range_s)
        # A capture cannot outlast the frame it is: a slow shutter slows
        # the stream.
        frame_s = max(frame_s, exposure * (1.0 + (1.0 / ratio if wdr else 0.0)))
        moving_share = self.py_random.uniform(*self.moving_share_range)
        fov_draw = self.py_random.uniform(*self.horizontal_fov_range_deg)
        pitch_draw = self.py_random.uniform(*self.camera_pitch_range_deg)
        seed = self.py_random.randrange(2**31)
        grain_seed = self.py_random.randrange(2**31)

        scene = first_frame(scene_of(data))
        labels = self.depth_provider.get_labels(scene)
        movers: list[Mover] = []
        standing = depth_m = None
        if labels is not None and labels.shape[:2] == (height, width):
            fov_deg, pitch_deg = self.depth_provider.settle_view(scene, fov_draw, pitch_draw)
            depth_m = self.depth_provider.get_metric_depth(scene)
            movers = self._movers(
                labels,
                depth_m,
                self.depth_provider.get_vehicles(scene),
                luminance(to_linear_unit(scene)[0]),
                moving_share,
                fov_deg,
                pitch_deg,
                np.random.default_rng(seed),
            )
            # What stands on the ground, for what is in front of a mover.
            standing = ~_among(labels, (*GROUND, SceneClass.WATER, SceneClass.SKY))
        # No displacement longer than the frame can carry, whatever the
        # timing drawn: the slowest stage sets it for all of them.
        longest_s = max(exposure, frame_s if trail_weight > 0.0 else 0.0)
        limit = _MAX_SHIFT_SHARE * float(np.hypot(height, width))
        capped = []
        for mover in movers:
            speed = float(np.hypot(*mover.velocity))
            if speed * longest_s > limit:
                factor = limit / (speed * longest_s)
                mover = mover._replace(
                    velocity=(mover.velocity[0] * factor, mover.velocity[1] * factor)
                )
            capped.append(mover)
        record_draw(
            exposure_s=exposure,
            trail_weight=trail_weight,
            wdr_ratio=wdr_ratio,
            movers=len(capped),
            longest_smear_px=max(
                (float(np.hypot(*mover.velocity)) * exposure for mover in capped), default=0.0
            ),
        )
        return {
            "movers": capped,
            "exposure_s": exposure,
            "trail_weight": trail_weight,
            "trail_threshold": trail_threshold,
            "frame_s": frame_s,
            "wdr_ratio": wdr_ratio,
            "wdr_knee": wdr_knee,
            "readout_s": readout,
            "standing": standing if capped else None,
            "depth_m": depth_m if capped else None,
            "grain_seed": grain_seed,
        }

    def _movers(
        self,
        labels: np.ndarray,
        depth_m: np.ndarray,
        views: list[VehicleView] | None,
        brightness: np.ndarray,
        moving_share: float,
        fov_deg: float,
        pitch_deg: float,
        rng: np.random.Generator,
    ) -> list[Mover]:
        """The vehicles and people of the frame, and a motion for each that moves.

        Each is a box, its mask, what the reader calls it (``None`` for a
        person) and which end it shows: from the reader's views where there
        are any, and from the connected pieces of the labels otherwise.
        """
        height, width = labels.shape[:2]
        focal = (width / 2.0) / float(np.tan(np.deg2rad(fov_deg) / 2.0))
        centre = ((width - 1) / 2.0, (height - 1) / 2.0)
        pitch = float(np.deg2rad(pitch_deg))
        smallest = max(_MIN_PIXELS, _MIN_AREA_SHARE * height * width)
        largest = _MAX_AREA_SHARE * height * width

        found: list[tuple[tuple[int, int, int, int], np.ndarray, str | None, float]] = []
        vehicles = labels == SceneClass.VEHICLE
        if views:
            for view in views:
                left, top = max(0, int(round(view.box[0]))), max(0, int(round(view.box[1])))
                right = min(width, int(round(view.box[0] + view.box[2])))
                bottom = min(height, int(round(view.box[1] + view.box[3])))
                if right <= left or bottom <= top:
                    continue
                mask = vehicles[top:bottom, left:right]
                if view.mask is not None and view.mask.shape == mask.shape:
                    mask = view.mask
                outline = np.asarray(mask, dtype=bool)
                found.append(((left, top, right, bottom), outline, view.kind, view.facing))
        else:
            for box, mask in _pieces(vehicles):
                # A piece that fills little of its box is a queue, not a car.
                if mask.mean() < _MIN_BOX_FILL:
                    continue
                found.append((box, mask, "", 0.0))
        found += [(box, mask, None, 0.0) for box, mask in _pieces(labels == SceneClass.PERSON)]

        ground = _among(labels, GROUND)
        road = labels == SceneClass.ROAD
        # The road and what stands on it, its small gaps closed: made when
        # the first vehicle on a road asks for it.
        passable: np.ndarray | None = None
        movers = []
        for box, mask, kind, facing in found:
            # Every one takes its draws, moving or not, so that one more or
            # less re-rolls no other's.
            moves = rng.random() < moving_share
            stray = float(rng.normal(0.0, 1.0))
            turned = bool(rng.random() < 0.5)
            lean_right = bool(rng.random() < 0.5)
            if kind is None:
                speed = rng.uniform(*self.pedestrian_speed_range_mps)
                heading = float(rng.uniform(0.0, 2.0 * np.pi))
            else:
                speed = rng.uniform(*self.vehicle_speed_range_mps)
                heading = 0.0
            area = int(mask.sum())
            if not moves or area < smallest or area > largest:
                continue
            left, top, right, bottom = box
            rows, columns = np.nonzero(mask)
            distance = float(np.median(depth_m[top:bottom, left:right][mask]))
            if kind is not None:
                # On a road, if most of the ground round it is one.
                margin = max(3, round(0.25 * min(right - left, bottom - top)))
                about = (
                    slice(max(0, top - margin), min(height, bottom + margin)),
                    slice(max(0, left - margin), min(width, right + margin)),
                )
                grounds, roads = int(ground[about].sum()), int(road[about].sum())
                on_road = grounds >= 8 and 2 * roads >= grounds
                if on_road and passable is None:
                    drivable = _among(
                        labels, (SceneClass.ROAD, SceneClass.VEHICLE, SceneClass.PERSON)
                    ).astype(np.uint8)
                    passable = (
                        cv2.morphologyEx(
                            drivable,
                            cv2.MORPH_CLOSE,
                            np.ones((_ROAD_GAP_PX, _ROAD_GAP_PX), np.uint8),
                        )
                        > 0
                    )
                course, sight, by_road = vehicle_course(
                    box,
                    mask,
                    distance,
                    _VEHICLE_SIZE_M.get(kind, _VEHICLE_SIZE_M["car"]),
                    passable if on_road else None,
                    focal,
                    pitch,
                    centre,
                    lean_right,
                )
                spread = _HEADING_SPREAD_DEG * (1.0 if by_road else _OUTLINE_SPREAD_FACTOR)
                heading = course + float(np.deg2rad(stray * spread))
                # Which way along it: a vehicle whose rear the reader sees
                # is going away and one whose front it sees is coming; one
                # it could not read, either.
                goes_away = bool(np.cos(heading - sight) > 0.0)
                if abs(facing) >= _FACING_SURE:
                    turned = goes_away != (facing > 0.0)
                if turned:
                    heading += np.pi
                # A vehicle takes the shadow under it along.
                box, mask = with_contact_shadow(box, mask, ground, brightness)
            velocity = image_velocity(
                left + float(columns.mean()),
                top + float(rows.mean()),
                distance,
                speed,
                float(heading),
                focal,
                pitch,
                centre,
            )
            movers.append(Mover(box, mask, velocity, distance))
        return movers

    def legibility_planes(
        self, params: dict[str, Any], before: np.ndarray, after: np.ndarray
    ) -> dict[str, Any] | None:
        """The blur a smear is: a line's spread is its length over the root of twelve."""
        del after
        movers = params.get("movers") or []
        if not movers:
            return None
        blur = np.zeros(before.shape[:2], dtype=np.float32)
        for mover in movers:
            left, top, right, bottom = mover.box
            smear = float(np.hypot(*mover.velocity)) * params["exposure_s"] / np.sqrt(12.0)
            region = blur[top:bottom, left:right]
            region[mover.mask] = np.maximum(region[mover.mask], smear)
        return {"blur": blur}

    def apply(
        self,
        img: np.ndarray,
        movers: list[Mover],
        exposure_s: float,
        trail_weight: float,
        trail_threshold: float,
        frame_s: float,
        wdr_ratio: float,
        wdr_knee: float,
        readout_s: float,
        standing: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        grain_seed: int = 0,
        **params: Any,
    ) -> np.ndarray:
        """Put each mover back over its filled-in background as the camera's timing shows it.

        Behind whatever stands nearer than it, and with the frame's grain
        put back where the smear averaged it away.
        """
        longest_s = max(exposure_s, frame_s if trail_weight > 0.0 else 0.0)
        height = img.shape[0]
        moving = [
            mover
            for mover in movers
            # Its travel in the longest of the camera's times, or in the
            # time its own rows take to read.
            if float(np.hypot(*mover.velocity))
            * max(longest_s, (mover.box[3] - mover.box[1]) / height * readout_s)
            >= _NEGLIGIBLE_PX
        ]
        if not moving:
            return img
        linear, scale, is_integer = to_linear_unit(img)
        out = linear.copy()
        height, width = linear.shape[:2]
        limit = _MAX_SHIFT_SHARE * float(np.hypot(height, width))
        touched = np.zeros((height, width), dtype=bool)
        for mover in moving:
            _put_mover(
                out, linear, mover, limit, exposure_s, trail_weight, trail_threshold, frame_s,
                wdr_ratio, wdr_knee, readout_s, standing, depth_m, touched,
            )  # fmt: skip
        restore_grain(out, linear, touched, grain_seed)
        return from_linear_unit(out, scale, is_integer, img.dtype)
