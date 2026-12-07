"""The edge enhancement of a surveillance camera's image processor, turned up.

Physical model
--------------
A small sensor behind a cheap lens gives a soft picture, and a picture that
looks soft does not sell a camera. So every surveillance ISP sharpens, and
ships with the sharpening well up: the block is called edge enhancement, and
it is an unsharp mask on the luma channel after gamma. The picture is
blurred, the blur is taken from the picture, and what is left, the detail,
is added back multiplied by a gain::

    Y' = Y + gain * core(Y - blur(Y))

Three things come of it, none of them more detail:

**Halos.** Beside an edge the blur lies between the two sides, so the detail
is positive on the bright side and negative on the dark, and adding it back
pushes each side away from the other: a bright line along the bright side
of every edge and a dark line along the dark. Its width is the blur's, a
pixel or two on the sensor, and its depth the gain's. A black letter on a
white plate gets a white outline, and a dark figure against a wall a pale
one, which is contrast the scene never had and exactly where a detector
looks.

**Noise made into texture.** Noise is all detail, so the gain multiplies it
whole. The ISP knows it, and cores the detail: differences under a
threshold are taken for noise and left alone. What passes the threshold is
amplified, so above it grain turns into a hard, crawling speckle, and with
the threshold set high fine low-contrast texture is left flat while every
strong edge is outlined, the look of cheap footage.

**Clipping.** The overshoot of an edge near white or black has nowhere to
go. A limiter holds each pixel to a margin past the brightest and darkest
of its neighbourhood, and the margin is set generously.

It is done on the gamma-encoded luma because that is where a camera does
it, after tone mapping and before the encoder, and the same step is added
to all three channels as a luma change is. In linear light the halos would
be shallower in the shadows and deeper in the highlights than a camera's.

The radius is in pixels of the frame as it is given. A camera sharpens each
of its streams at that stream's size, after scaling it, so a sub-stream
640 wide has halos as many pixels across as the main stream's, and a frame
reduced for training is sharpened as the stream of that size would be.

References:

* Polesel, A., Ramponi, G., Mathews, V. J. (2000). Image enhancement via
  adaptive unsharp masking. IEEE Transactions on Image Processing 9(3).
* Ramanath, R., Snyder, W. E., Yoo, Y., Drew, M. S. (2005). Color image
  processing pipeline. IEEE Signal Processing Magazine 22(1): where edge
  enhancement sits in a camera, after gamma and on luma.
"""

from __future__ import annotations

from typing import Annotated, Any

import cv2
import numpy as np
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transforms_interface import BaseTransformInitSchema
from pydantic import AfterValidator

from surmentations.base import CameraTransform
from surmentations.diagnostics import record_draw

# Rec. 709 luma weights, applied to gamma-encoded values as a camera does.
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def enhance_edges(
    encoded: np.ndarray,
    gain: float,
    sigma_px: float,
    coring: float,
    overshoot: float,
) -> np.ndarray:
    """An unsharp mask on the luma of ``encoded``, ``(H, W, 3)`` float32 in ``[0, 1]``.

    ``coring`` is the threshold under which detail is left alone, and
    ``overshoot`` how far past the brightest and darkest of its
    neighbourhood a pixel may be pushed, both in the same units. The
    neighbourhood is the square the blur reaches, two sigmas each way.
    Returns a new array, not clipped to ``[0, 1]``.
    """
    luma = encoded @ _LUMA
    detail = luma - cv2.GaussianBlur(luma, (0, 0), sigma_px)
    if coring > 0.0:
        # Soft coring: the threshold is taken off what passes it, so that
        # the detail does not jump as it crosses.
        detail = np.sign(detail) * np.maximum(np.abs(detail) - np.float32(coring), 0.0)
    sharpened = luma + np.float32(gain) * detail
    reach = 2 * int(np.ceil(2.0 * sigma_px)) + 1
    kernel = np.ones((reach, reach), dtype=np.uint8)
    ceiling = cv2.dilate(luma, kernel) + np.float32(overshoot)
    floor = cv2.erode(luma, kernel) - np.float32(overshoot)
    sharpened = np.clip(sharpened, floor, ceiling)
    return encoded + (sharpened - luma)[..., None]


class EdgeEnhancement(CameraTransform):
    """The halos and hardened grain of an image processor's sharpening.

    Args:
        gain_range: how many times the detail is added back, drawn per call.
            0 is no sharpening; cameras ship at 1 to 2 and are often set
            higher; at 3 and above every edge carries a plain outline.
        radius_range_px: the sigma of the blur the detail is taken from, in
            pixels of the frame, drawn per call. It is the halo's width:
            under 1 crisps the finest detail, 2 to 3 outlines whole objects.
        coring_range: the difference in luma, of full scale, under which
            detail is taken for noise and left alone, drawn per call. 0
            amplifies everything, the noise with it; 0.02 leaves flat
            areas flat and low-contrast texture with them.
        overshoot_range: how far past the brightest and darkest of its
            neighbourhood a pixel may be pushed, of full scale, drawn per
            call. It is the depth a halo is allowed.

    Targets:
        image

    Image types:
        uint8, float32
    """

    class InitSchema(BaseTransformInitSchema):
        """The arguments of ``EdgeEnhancement`` as Albumentations validates them: each
        range ordered low to high and within the bounds given here.
        """

        gain_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 8.0)),
        ]
        radius_range_px: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.4, 12.0)),
        ]
        coring_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 0.2)),
        ]
        overshoot_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]

    def __init__(
        self,
        gain_range: tuple[float, float] = (0.8, 3.0),
        radius_range_px: tuple[float, float] = (0.7, 2.0),
        coring_range: tuple[float, float] = (0.0, 0.02),
        overshoot_range: tuple[float, float] = (0.05, 0.25),
        p: float = 0.5,
    ):
        """Store the ranges; each argument is described in the class docstring."""
        super().__init__(p=p)
        self.gain_range = gain_range
        self.radius_range_px = radius_range_px
        self.coring_range = coring_range
        self.overshoot_range = overshoot_range

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Draw the gain, the blur's sigma, the coring and the limit."""
        del params, data
        drawn = {
            "sigma_px": self.py_random.uniform(*self.radius_range_px),
            "gain": self.py_random.uniform(*self.gain_range),
            "coring": self.py_random.uniform(*self.coring_range),
            "overshoot": self.py_random.uniform(*self.overshoot_range),
        }
        record_draw(gain=drawn["gain"], sigma_px=drawn["sigma_px"])
        return drawn

    def apply(
        self,
        img: np.ndarray,
        gain: float,
        sigma_px: float,
        coring: float,
        overshoot: float,
        **params: Any,
    ) -> np.ndarray:
        """Sharpen the gamma-encoded luma and add the step to every channel."""
        if gain <= 1e-6:
            return img
        is_integer = np.issubdtype(img.dtype, np.integer)
        encoded = img.astype(np.float32) / 255.0 if is_integer else img.astype(np.float32)
        out = enhance_edges(encoded, gain, sigma_px, coring, overshoot)
        np.clip(out, 0.0, 1.0, out=out)
        if is_integer:
            return np.rint(out * 255.0).astype(img.dtype)
        return out.astype(img.dtype)
