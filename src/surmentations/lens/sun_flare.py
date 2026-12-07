"""Physically-motivated compound lens flare.

Real lens flare is not a single glow blob but the sum of several distinct
optical phenomena, all keyed off the line through the light source and the
image (optical) center:

1. **Veiling glare** — a broad, low-intensity haze radiating from the light
   source, caused by diffuse scattering inside the lens.
2. **Halo** — a ring at a roughly fixed angular radius from the light,
   caused by reflection off a single lens element.
3. **Ghosts** — a chain of scaled, recolored copies of the aperture shape,
   caused by light bouncing between multiple internal lens elements before
   reaching the sensor. Because each internal reflection roughly mirrors the
   ray through the lens's optical axis, ghosts line up along the
   light-source-to-image-center line, including *past* the center on the
   opposite side.
4. **Diffraction streaks** — radial spikes from the iris diaphragm's edges
   (an optional "star" pattern).
5. **Dispersion ring** — a narrow rainbow annulus. Unlike the halo this is a
   *diffraction corona* whose radius scales with wavelength, so it separates
   into spectral bands rather than being one tinted ring.

Artefacts specific to surveillance cameras
------------------------------------------
The list above is what any lens does. A fixed CCTV camera adds its own, and
they are often the more recognisable half of the picture — footage is
identifiable as surveillance footage largely by these:

6. **Scratches on the dome or window.** Almost every fixed camera looks
   through an acrylic dome or a weather window, and those get scuffed by
   cleaning, grit and UV ageing. A scratch scatters light perpendicular to
   its own length, throwing a streak across the source. These are *not* the
   iris starburst: arbitrary angles, arbitrary count, unequal lengths, no
   symmetry.
7. **CCD vertical smear.** In an interline or frame-transfer CCD, a source
   bright enough to saturate a well leaks charge into the vertical shift
   register *during* transfer, smearing it uniformly down the entire column.
   The hard-edged full-height stripe through a streetlight is the signature
   artefact of older surveillance video. A CMOS sensor does not do this.
8. **IR-cut leakage.** A day/night camera swings its IR-cut filter out of the
   path at night, and silicon stays sensitive well past 700 nm where all
   three Bayer dyes leak — so hot sources bloom magenta-red, over a wider
   radius than the visible glare.
9. **Flat-window secondary ghost.** A plane protective window reflects a few
   percent at each face; the double bounce returns a faint displaced copy of
   the source. It does **not** lie on the source-to-centre line, because its
   offset comes from the window's thickness and tilt rather than from the
   optical axis — which is exactly how to tell it from a lens ghost.
10. **Onion-ring bokeh.** Concentric turning marks left on a moulded
    aspherical element by the diamond tool that cut its mould. Invisible in a
    focused image, they print straight through any defocused highlight, and
    they mark out the cheap moulded asphericals these lenses use.

11. **The fan a wiped dome throws.** A cloth drawn across an acrylic dome
    leaves swaths of fine grooves, a few micrometres apart and nearly
    parallel along each stroke. A scratch as wide as a few wavelengths
    diffracts as a slit does, across its own length and further for longer
    wavelengths, which is where the colour of a scratched surface in the
    sun comes from (Werner et al. 2017); and the fine streaks a wiper or a
    cloth leaves on glass act on a light behind them much as a grating
    does. One groove alone spreads the light across itself to about
    ``wavelength / width`` and colours it only weakly, since nothing of
    its pattern but the scale goes with the wavelength. A swath of them is
    a diffraction grating: it sends the sun's light off across the
    grooves, each wavelength to its own angle
    (``sin(theta) = m * wavelength / spacing``), so on the sensor the
    source throws a ray of repeated spectra, and where the orders overlap,
    the pale pinks and greens of a soap film.

    The dome is far inside the lens's focus, so a pixel gathers the light
    of the patch of dome it looks through, and what it has of the sun is
    what the grooves there turn through the angle between the sun and the
    direction it looks in. That whole angle is ``theta``: a dome faces the
    lens wherever the lens looks through it. (A flat window has one
    normal, and its grooves obey
    ``spacing * (sin(theta_m) - sin(theta_i)) = m * wavelength`` about it;
    near the sun the two agree.) Past a right angle from the sun the dome
    is in its own shadow, and up to there the light on it falls as the
    cosine.

    One stroke differs from the next in direction, so a wiped dome throws
    a fan of rays. The strokes lie side by side over the whole dome, so
    the fan is an even field of light and not bright rays with dark
    between them. In spacing they differ by a tenth or so, and so does
    one stroke across its width, which from the second order on is half
    an order: what varies over the fan is its colour, in patches a few
    degrees long, each ray in its own beside the next. Grooves all of one
    spacing would lay the colours in arcs round the sun, and a wiped
    window in the sun shows none. The colours are what a sensor
    makes of them and not an eye: its three filters are narrower and its
    red ends at the infrared-cut filter, which still tells the fourth
    and fifth orders apart where an eye's wider channels have added them
    up to a pale tint
    (:func:`~surmentations.utils.spectral.sensor_rgb`). It needs no sun
    in the picture: light from well outside the field of view is turned
    into it, and a frame can be covered by the fan of a sun that is
    nowhere in it.

12. **Dust on the dome, lit by the sun.** A dome out of doors carries dust,
    and each grain in the sun sends some of its light into the lens. This
    is the second term of the image a dirty lens forms (Gu et al. 2009):
    the scene, dimmed by what the layer absorbs, plus what the layer
    gathers from the light outside the picture and sends in, both blurred
    by the lens's defocus of a layer that close, ``I = I0 (a * k) + Ia * k``.
    Under an overcast sky the light gathered is the whole sky's and
    :class:`~surmentations.lens.dirt.DirtSoil` draws it; under the sun it
    is the sun's, from one direction, and it is drawn here.

    A grain is centimetres from a lens focused at infinity, so it is not
    imaged as a grain: it is the aperture's disc, ``k``, its light spread
    over a circle ``aperture / distance`` across, some degrees. Most dust
    is too fine and too much to show singly and makes a milky veil that
    takes the contrast out of the picture. The coarse grains show as
    discs, soft and wide behind an open iris and small behind one stopped
    down for the daylight. How many grains there are of each size falls
    off as it does on any surface dust has settled on, by the
    distribution cleanliness is specified with (IEST-STD-CC1246: the
    number over a diameter ``D`` goes as ``10^(-0.926 log10(D)^2)``).

    A grain large against the wavelength sends half of what it scatters
    forwards, into a lobe about ``wavelength / diameter`` wide, 6 degrees
    for a grain of 5 micrometres, and the rest widely (Bohren and Huffman
    1983; Dittman 2002 for dust on optics). So the veil is brightest
    towards the sun and falls off round it, but none of the frame is free
    of it. The sun need not be in the picture for this either.

13. **Starbursts on the sun's glints.** Chrome, a mirror or a wet
    windscreen shows the sun as a point in the picture: a small image of
    it, far over the exposure. The lens spreads each of them as it spreads
    the sun, and in daylight its iris is stopped well down, so each has
    the iris's starburst, a spike thrown across every straight edge. There
    is one iris, so every glint in a frame has the same spikes at the same
    angles, which is how they are told from anything on the glinting
    surface. They are found in the frame itself, as its small patches
    clipped to white.

A source outside the frame
--------------------------
The sun does not have to be in the picture to flare it. A road camera looks
down, so the sun is more often just past the top edge or a side edge than in
the frame, and then its core never reaches the sensor. What does reach it is
the tail of the veiling glare and the ghosts, which lie on the line through
the image centre whether or not the source itself is imaged. That is the
commonest flare in daytime surveillance footage: one or two tinted polygons
on the road, on the far side of the centre from a sun that is nowhere to be
seen. The CCD smear is the one artefact that needs the source on the sensor,
since it is charge from the source's own pixels, so it is dropped then.

Ghosts are drawn as added radiance in linear light, after the rest of the
flare has been converted to it. The rest is built in sRGB-encoded units and
decoded as a whole, which suits the glare around the source; but decoding
crushes faint values (a ghost written at 7/255 adds 0.002 of full scale),
so a ghost drawn that way was visible only where the glare under it lifted
it, and one from a sun outside the frame, with no glare under it, was not
visible at all. In linear light a ghost's brightness is its own, wherever
it falls.

References:

* Hullin, M., Eisemann, E., Seidel, H.-P., Lee, S. (2011). Physically-based
  real-time lens flare rendering. ACM Transactions on Graphics 30(4). This
  is a stylized, real-time-friendly approximation of that model, not a full
  wave-optics simulation.
* Werner, S., Velinov, Z., Jakob, W., Hullin, M. B. (2017). Scratch
  iridescence: wave-optical rendering of diffractive surface structure.
  ACM Transactions on Graphics 36(6). A scratch as a slit, its light
  spread across it, and where the colours of many come from.
* Gu, J., Ramamoorthi, R., Belhumeur, P., Nayar, S. (2009). Removing image
  artifacts due to dirty camera lenses and thin occluders. ACM SIGGRAPH
  Asia. The image a dirty lens forms: attenuation and gathered light, both
  defocused.
* Dittman, M. G. (2002). Contamination scatter functions for stray-light
  analysis. Proc. SPIE 4774, 99-110; and IEST-STD-CC1246, Product
  cleanliness levels: the sizes of the particles on a surface, as NIST's
  SCATMECH library gives them.
* Bohren, C. F., Huffman, D. R. (1983). Absorption and Scattering of Light
  by Small Particles. Wiley. Diffraction by a particle large against the
  wavelength.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any

import cv2
import numpy as np
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transforms_interface import BaseTransformInitSchema
from pydantic import AfterValidator, Field

from surmentations import mode
from surmentations.base import CameraTransform, scene_fov
from surmentations.diagnostics import record_draw
from surmentations.utils.grids import centered_grid, pixel_grid, radial_distance
from surmentations.utils.photometry import from_linear_unit, srgb_to_linear, to_linear_unit
from surmentations.utils.spectral import (
    RGB_WAVELENGTHS_NM,
    ghost_tint,
    sensor_rgb,
    wavelength_to_rgb,
)


def polygon_distance(
    dy: np.ndarray,
    dx: np.ndarray,
    blades: int,
    rotation: float,
    scalar: Callable[[float], Any] = mode.scalar,
) -> np.ndarray:
    """Signed distance to a regular ``blades``-gon: 0 at centre, 1 on the edge.

    The maximum over the polygon's edge half-planes, which is what gives a
    defocused point its polygonal aperture shape. ``blades < 3`` falls back to
    a circle. ``dy``/``dx`` may be broadcastable axes rather than full grids.

    ``scalar`` decides the precision of the field: by default the mode's
    (float32 in fast mode, the reference code's float64 in exact mode).
    """
    if blades < 3:
        return np.sqrt(dx**2 + dy**2)
    angles = rotation + 2.0 * np.pi * np.arange(blades) / blades
    planes = [dx * scalar(np.cos(a)) + dy * scalar(np.sin(a)) for a in angles]
    return np.max(np.stack(planes, axis=0), axis=0) / scalar(np.cos(np.pi / blades))


def aperture_image(
    size: int, blades: int, rotation: float, edge_gain: float, onion_rings: float = 0.0
) -> np.ndarray:
    """``(size, size)`` image of the aperture: the shape a ghost actually takes.

    A ghost is an out-of-focus image of the iris opening, so it is a polygon
    with one side per aperture blade — not a soft circular blob. Near-field
    Fresnel diffraction at the iris edge also leaves the rim brighter than
    the middle with a couple of damped ripples inside it, which is why real
    ghosts read as crisp-edged discs with structure rather than as airbrushed
    dots.
    """
    dy, dx = centered_grid(size, scale=size / 2.0)
    dist = polygon_distance(dy, dx, blades, rotation)

    inside = np.clip(1.0 - dist, 0.0, 1.0)
    body = np.clip(inside / 0.06, 0.0, 1.0)

    # Diffraction rim plus two damped inward ripples.
    rim = np.exp(-(((dist - 0.93) / 0.07) ** 2))
    ripple = 0.25 * np.exp(-(((dist - 0.78) / 0.06) ** 2)) + 0.12 * np.exp(
        -(((dist - 0.62) / 0.06) ** 2)
    )

    # "Onion rings": concentric turning marks left on a moulded aspherical
    # element by the diamond tool that cut its mould. They are invisible in a
    # focused image but print straight through any defocused highlight, and
    # they are a signature of the cheap moulded asphericals in small
    # surveillance lenses — a premium ground element does not show them.
    onion = 1.0 + onion_rings * np.cos(2.0 * np.pi * dist * _ONION_RING_COUNT)

    return body * (0.35 + edge_gain * rim + ripple) * onion


# Resolution the diffraction pattern is computed at. The FFT is cached, so
# this is paid once per blade count for the life of the process.
_DIFFRACTION_RESOLUTION = 512

# Concentric turning rings across a moulded aspherical element's radius.
_ONION_RING_COUNT = 7.0

# Silicon's residual sensitivity past the visible band leaks through all three
# Bayer dyes, but least through green — so IR bloom reads magenta-red.
_IR_LEAK_COLOUR = np.array([255.0, 90.0, 150.0], dtype=np.float32)

# A scratch throws a streak only a couple of pixels wide, so the Gaussian is
# evaluated only within this many pixels of its axis — beyond about four sigma
# it contributes nothing a uint8 image can represent.
_SCRATCH_WIDTH_PX = 1.6
_SCRATCH_CUTOFF_PX = 4.0 * _SCRATCH_WIDTH_PX

# Exponent the diffraction power spectrum is raised to before use. See
# `diffraction_starburst` — the raw range core-to-spike is ~1e5:1.
_STARBURST_COMPRESSION = 0.2


@lru_cache(maxsize=8)
def diffraction_starburst(blades: int) -> np.ndarray:
    """Fraunhofer diffraction pattern of the aperture: the real starburst.

    A starburst is not a drawn cross — it is the **far-field diffraction
    pattern of the iris opening**, which is the squared magnitude of that
    opening's Fourier transform. Computing it that way rather than stamping
    ``|cos(N theta)|^90`` spikes gets three things right for free that a
    synthetic pattern has to fake, badly:

    * the spike count and orientation follow from the blade geometry (an even
      blade count gives N spikes because opposite edges are parallel and
      their spikes coincide; an odd count gives 2N),
    * each spike carries the **fringe structure** of the edge that threw it,
      fading in bright and dark bands rather than as a smooth taper,
    * the central core is a genuine Airy-like disc of the right relative size.

    Returned normalised to a peak of 1 and strongly compressed. The raw power
    spectrum spans five orders of magnitude between the central core and the
    spikes, which is faithful — in a real photograph you only *see* the
    spikes because the core is blown far past saturation while they sit just
    above the noise floor. Since this pattern is added to an unsaturated
    image rather than run through a sensor, that range is tone-mapped here
    instead. The compression is a display choice, not a claim about the
    optics; the *structure* — spike count, orientation and fringing — is the
    physics and is untouched by it.

    Cached per blade count: the pattern is rotation-independent here and is
    rotated at use, which is exact, since rotating an aperture rotates its
    transform by the same angle.
    """
    size = _DIFFRACTION_RESOLUTION
    dy, dx = centered_grid(size, scale=size / 2.0)
    # The aperture occupies a small part of the grid so the transform is
    # finely sampled — zero padding sets the resolution of the pattern.
    # Always in float64: the pattern is cached, and must not depend on the
    # mode the process was in when it was first asked for.
    dist = polygon_distance(dy * 4.0, dx * 4.0, blades, 0.0, scalar=np.float64)
    aperture = (dist <= 1.0).astype(np.float32)

    spectrum = np.fft.fftshift(np.fft.fft2(aperture))
    power = np.abs(spectrum) ** 2
    power /= max(float(power.max()), 1e-30)
    compressed = power**_STARBURST_COMPRESSION

    # Window the pattern to zero at the edge of its own grid. The true
    # diffraction pattern decays forever; the FFT grid truncates it, and
    # since the compressed pattern still has a broad low-level floor out
    # there, stamping it onto the canvas left a visible **rectangle** around
    # the source where that floor stopped abruptly. The window makes the
    # truncation graceful instead of a step.
    dy_n, dx_n = centered_grid(size, scale=size / 2.0)
    radius = np.sqrt(dx_n**2 + dy_n**2)
    # Flat across the region the spikes actually occupy, rolling off only
    # over the outer third — a window that starts falling at the centre
    # (a plain (1-r)^2, say) shortens the spikes, which is the one feature
    # worth preserving.
    ramp = np.clip((1.0 - radius) / 0.35, 0.0, 1.0)
    window = ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep
    return (compressed * window).astype(np.float32)


def _add_starburst(
    canvas: np.ndarray,
    color: np.ndarray,
    source: tuple[float, float],
    size: int,
    blades: int,
    rotation: float,
) -> None:
    """Add the diffraction starburst to ``canvas``, centred on the source.

    Diffraction angle scales with wavelength, so the pattern is sampled at a
    different scale per channel: red diffracts furthest and blue least, which
    is why real starburst spikes fan out into colour along their length
    instead of staying white.
    """
    pattern = diffraction_starburst(max(blades, 3))

    half = size / 2.0
    x0 = max(0, int(np.floor(source[0] - half)))
    y0 = max(0, int(np.floor(source[1] - half)))
    x1 = min(canvas.shape[1], int(np.ceil(source[0] + half)))
    y1 = min(canvas.shape[0], int(np.ceil(source[1] + half)))
    if x1 <= x0 or y1 <= y0:
        return

    # Sample the cached pattern over just the part of the canvas it lands on.
    dy = (np.arange(y0, y1, dtype=np.float32) - source[1]).reshape(-1, 1)
    dx = (np.arange(x0, x1, dtype=np.float32) - source[0]).reshape(1, -1)
    cos_r, sin_r = mode.scalar(np.cos(rotation)), mode.scalar(np.sin(rotation))
    rot_x = dx * cos_r - dy * sin_r
    rot_y = dx * sin_r + dy * cos_r

    # rot_x/rot_y are still broadcastable axes; cv2.remap needs dense maps.
    shape = np.broadcast_shapes(rot_x.shape, rot_y.shape)
    rot_x = np.broadcast_to(rot_x, shape)
    rot_y = np.broadcast_to(rot_y, shape)

    centre = pattern.shape[0] / 2.0
    if mode.fast():
        # The same sampling as below, which is a rotation, a scale and a
        # shift: an affine warp, which OpenCV does without being handed two
        # frame-sized maps of where each pixel comes from. It places a sample
        # to 1/32 of a pattern pixel where the maps place it exactly.
        cos_r, sin_r = float(np.cos(rotation)), float(np.sin(rotation))
        from_x, from_y = x0 - source[0], y0 - source[1]
        planes = []
        for channel in range(3):
            scale = float(RGB_WAVELENGTHS_NM[channel] / RGB_WAVELENGTHS_NM[1])
            per = centre / (half * scale)
            to_pattern = np.array(
                [
                    [per * cos_r, -per * sin_r, per * (from_x * cos_r - from_y * sin_r) + centre],
                    [per * sin_r, per * cos_r, per * (from_x * sin_r + from_y * cos_r) + centre],
                ]
            )
            sampled = cv2.warpAffine(
                pattern,
                to_pattern,
                (x1 - x0, y1 - y0),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            planes.append(sampled * np.float32(color[channel]))
        region = canvas[y0:y1, x0:x1]
        region += cv2.merge(planes)
        return
    for channel in range(3):
        # Diffraction scales the pattern linearly with wavelength.
        scale = float(RGB_WAVELENGTHS_NM[channel] / RGB_WAVELENGTHS_NM[1])
        pixels_per_unit = centre / (half * scale)
        map_x = np.ascontiguousarray(rot_x * pixels_per_unit + centre, dtype=np.float32)
        map_y = np.ascontiguousarray(rot_y * pixels_per_unit + centre, dtype=np.float32)
        sampled = cv2.remap(
            pattern,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        canvas[y0:y1, x0:x1, channel] += sampled * color[channel]


# The ring's colour depends only on radius, so it tables into one dimension
# instead of costing a full-frame pass per wavelength sample.
_RING_LUT_SIZE = 2048
_RING_LUT_MAX_RADIUS = 1.6
_RING_SPECTRUM_SAMPLES = 48


def dispersion_ring_profile(ring_radius: float, ring_width: float) -> np.ndarray:
    """Radial colour profile of a diffraction corona, integrated over wavelength.

    The corona's angular radius scales linearly with wavelength, so each
    wavelength lands on its own circle and the ring spreads into a spectrum.
    Evaluating that at only the three sRGB primaries produces three separate
    red, green and blue rings with visible gaps — unmistakably not a rainbow —
    so the spectrum is genuinely integrated across the visible band, with
    :func:`~surmentations.utils.spectral.wavelength_to_rgb` giving each
    sample its colour.

    Returned as a ``(_RING_LUT_SIZE, 3)`` lookup indexed by radius normalised
    to the image half-diagonal. Tabling it this way is what makes the
    integration affordable: the colour depends only on radius, so 48
    wavelengths cost 48 passes over a 2048-entry array instead of 48 passes
    over the whole frame — about 1 ms, against ~26 ms for the single
    full-frame gather that applies it.

    Deliberately **not** cached. Both parameters are drawn from continuous
    ranges per call, so a key built from them never repeats: measured over 40
    varied calls an ``lru_cache`` here returned a 0% hit rate, costing memory
    and implying a saving it could not deliver. Quantising the key hard enough
    to collide would have to be coarse enough to be visible. At 1 ms the build
    is not worth either.
    """
    radii = np.linspace(0.0, _RING_LUT_MAX_RADIUS, _RING_LUT_SIZE, dtype=np.float32)
    wavelengths = np.linspace(400.0, 700.0, _RING_SPECTRUM_SAMPLES, dtype=np.float32)
    colours = wavelength_to_rgb(wavelengths)

    profile = np.zeros((_RING_LUT_SIZE, 3), dtype=np.float32)
    reference = float(RGB_WAVELENGTHS_NM[1])
    width = max(ring_width, 1e-4)
    for wavelength, colour in zip(wavelengths, colours, strict=True):
        band_radius = ring_radius * float(wavelength) / reference
        band = np.exp(-((radii - band_radius) ** 2) / (2.0 * width**2))
        profile += band[:, None] * colour

    peak = float(profile.max())
    if peak > 1e-8:
        profile /= peak
    return profile


def _stretch_along(patch: np.ndarray, angle: float, factor: float) -> np.ndarray:
    """Stretch a square patch by ``factor`` along ``angle``, keeping its size.

    Astigmatism images an off-axis point as a short line rather than a point,
    so a ghost well away from the optical axis is visibly non-circular. Done
    as an affine warp about the patch centre, which keeps the paste geometry
    unchanged.
    """
    if factor <= 1.001:
        return patch
    # Warped in float32 in either mode. OpenCV interpolates a float64 image
    # differently from a float32 one, by up to 1.3% of the patch's peak,
    # which on a bright ghost is four 8-bit levels between the modes.
    patch = patch.astype(np.float32, copy=False)
    size = patch.shape[0]
    centre = (size / 2.0 - 0.5, size / 2.0 - 0.5)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # Rotate to the axis, scale x, rotate back — composed into one matrix.
    rotate = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    scale = np.array([[factor, 0.0], [0.0, 1.0]], dtype=np.float32)
    linear = rotate @ scale @ rotate.T
    offset = np.array(centre, dtype=np.float32) - linear @ np.array(centre, dtype=np.float32)
    matrix = np.concatenate([linear, offset.reshape(2, 1)], axis=1)
    warped: np.ndarray = cv2.warpAffine(
        patch, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    return warped


def add_sensor_smear(
    canvas: np.ndarray,
    colour: np.ndarray,
    source: tuple[float, float],
    strength: float,
    width_px: float,
) -> None:
    """Vertical bloom column through a bright source — the classic CCD artefact.

    An interline or frame-transfer CCD shifts charge down the sensor through
    the same columns that collect it. Under a source bright enough to saturate
    a well, charge leaks into the vertical shift register *while the transfer
    is happening*, so it is smeared uniformly down the entire column rather
    than blooming into neighbouring pixels. The result is a hard-edged stripe
    running the full height of the frame through the light, of roughly
    constant brightness — the single most recognisable signature of older
    surveillance footage.

    It is full-height by construction (every row of that column is shifted
    past the source) and near-achromatic, since the leakage is a charge effect
    rather than an optical one — it takes only the mild tint of whatever
    saturated the well.
    """
    if strength <= 1e-4 or width_px <= 0.0:
        return

    width = canvas.shape[1]
    columns = np.arange(width, dtype=np.float32)
    profile = np.exp(-0.5 * ((columns - source[0]) / max(width_px, 0.4)) ** 2)

    # Constant down the column: the smear is not a glow around the source, it
    # is charge dragged through the shift register, so it does not fall off
    # with distance from the light.
    canvas += profile[None, :, None] * colour * strength


def _near_line(
    height: int,
    width: int,
    through: tuple[float, float],
    sin_a: float,
    cos_a: float,
    reach: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of every pixel that could be within ``reach`` of a line.

    The line passes ``through`` a point along ``(cos_a, sin_a)``. It crosses
    each row once, or each column if it is nearer level than upright, and the
    pixels within reach of it are the few on either side of the crossing: a
    few thousand candidates on a frame of a million pixels. A superset of the
    band, for the caller to test exactly.
    """
    upright = abs(sin_a) >= abs(cos_a)
    # Along the axis the line crosses once per step, and across it.
    steps, span = (height, width) if upright else (width, height)
    origin_along, origin_across = (through[1], through[0]) if upright else (through[0], through[1])
    slope, steepness = (cos_a / sin_a, abs(sin_a)) if upright else (sin_a / cos_a, abs(cos_a))
    along = np.arange(steps)
    crossing = np.rint(origin_across + (along - origin_along) * slope).astype(np.int64)
    aside = int(np.ceil(reach / steepness)) + 1
    across = crossing[:, None] + np.arange(-aside, aside + 1)[None, :]
    along = np.broadcast_to(along[:, None], across.shape)
    inside = (across >= 0) & (across < span)
    along, across = along[inside], across[inside]
    return (along, across) if upright else (across, along)


def add_scratch_streaks(
    canvas: np.ndarray,
    colour: np.ndarray,
    source: tuple[float, float],
    scratches: list[tuple[float, float, float]],
) -> None:
    """Light scattered along fine scratches on a dome or protective window.

    Almost every fixed CCTV camera looks through an acrylic dome or a flat
    weather window, and those get scuffed by cleaning, grit and UV ageing. A
    scratch is effectively a cylindrical scatterer: it spreads light in the
    plane **perpendicular to its own length**, throwing a streak across the
    source.

    These are visually distinct from the iris starburst and must not be
    confused with it. A starburst is symmetric and its spike count is fixed by
    the blade geometry; scratch streaks sit at arbitrary angles, come in
    arbitrary numbers, and have unequal lengths and brightnesses because no
    two scratches are alike. A frame showing a handful of unequal streaks at
    odd angles is showing scratches, not diffraction.

    ``scratches`` is a list of ``(angle_rad, length_px, strength)``.
    """
    if not scratches:
        return
    height, width = canvas.shape[:2]
    if mode.fast():
        for angle, length, strength in scratches:
            if strength <= 1e-4 or length <= 1.0:
                continue
            sin_a, cos_a = float(np.sin(angle)), float(np.cos(angle))
            rows, cols = _near_line(height, width, source, sin_a, cos_a, _SCRATCH_CUTOFF_PX)
            # The arithmetic of the loop below, on those pixels alone.
            dx = cols.astype(np.float32) - source[0]
            dy = rows.astype(np.float32) - source[1]
            across = -dx * sin_a + dy * cos_a
            band = np.abs(across) <= _SCRATCH_CUTOFF_PX
            rows, cols, across = rows[band], cols[band], across[band]
            along = dx[band] * cos_a + dy[band] * sin_a
            core = np.exp(-0.5 * (across / _SCRATCH_WIDTH_PX) ** 2)
            falloff = np.exp(-np.abs(along) / max(length, 1.0))
            canvas[rows, cols] += (core * falloff)[:, None] * colour * strength
        return
    yy, xx = pixel_grid(height, width)
    dx = xx - source[0]
    dy = yy - source[1]

    for angle, length, strength in scratches:
        if strength <= 1e-4 or length <= 1.0:
            continue
        sin_a, cos_a = mode.scalar(np.sin(angle)), mode.scalar(np.cos(angle))

        # Distance across the streak's own axis. A scratch streak is only a
        # couple of pixels wide, so it is evaluated only in the thin band it
        # actually occupies: the band test is two multiplies per pixel,
        # against a transcendental over the whole frame for every scratch.
        across = -dx * sin_a + dy * cos_a
        band = np.abs(across) <= _SCRATCH_CUTOFF_PX
        if not band.any():
            continue

        along = (dx * cos_a + dy * sin_a) * np.ones_like(across)
        # Narrow across, long along, and fading with distance from the source.
        core = np.exp(-0.5 * (across[band] / _SCRATCH_WIDTH_PX) ** 2)
        falloff = np.exp(-np.abs(along[band]) / max(length, 1.0))
        canvas[band] += (core * falloff)[:, None] * colour * strength


# Sunlight's warm white in linear light: the light a ghost's coatings filter
# and a dome's grooves spread.
_SUNLIGHT_LINEAR = ((np.array([255.0, 244.0, 214.0]) / 255.0 + 0.055) / 1.055) ** 2.4


# -- The fan a wiped dome throws ---------------------------------------------

# The fan is drawn once in polar coordinates about the source, a strip of
# direction by the sine of the angle off the source, and read back at every
# pixel: its rays are functions of the two and of nothing else. The sine and
# not the angle, since a grating's orders are evenly spaced in it.
_FAN_BINS_PER_DEG = 4.0
_FAN_RADIAL_BINS = 320
# Wavelengths the rays' spectra are tabled at, past both ends of the visible
# so that a grating's unevenness has room to blur them.
_FAN_WAVELENGTHS_NM = np.arange(300.0, 801.0, 4.0, dtype=np.float32)
# Rays per degree of the fan, and how wide a ray is beside the gap to the
# next (the spread of directions among one stroke's grooves, as a Gaussian's
# sigma): strokes lie side by side over the whole dome, so their rays tile
# the fan, each about as wide as its share of it, and none narrower than
# the second figure, in degrees. How far a ray lies off its place in that
# tiling, as a share of the gap. Then how unevenly spaced a stroke's grooves
# are, how wide a groove is beside its spacing, and how much of a stroke's
# light comes off grooves in no order.
# Then how the strokes differ: each one's spacing from the cloth's own, as
# the standard deviation of its logarithm; the slow drift of that across
# the fan, likewise, and over how many degrees it wanders; how far the
# spacing wanders along one ray, likewise, and over what step of the sine;
# and the strokes' strengths. Last, the percentile of the fan's visible
# light that its strength is the level of: its bright rays, not its one
# brightest peak, behind which the rest of a fan is too faint to see.
_FAN_RAYS_PER_DEG = (1.0, 2.0)
_FAN_RAY_WIDTH = (0.6, 0.9)
_FAN_RAY_MIN_WIDTH_DEG = 0.3
_FAN_RAY_DISPLACEMENT = 0.2
_FAN_SPACING_JITTER = (0.008, 0.04)
_FAN_GROOVE_DUTY = (0.03, 0.12)
_FAN_SPACING_SCATTER = 0.12
_FAN_SPACING_DRIFT = 0.08
_FAN_SPACING_DRIFT_DEG = 7.0
_FAN_SPACING_WANDER = 0.1
_FAN_SPACING_WANDER_SINE = 0.06
_FAN_STRENGTH_SCATTER = 0.2
_FAN_LEVEL_PERCENTILE = 90.0
_FAN_UNORDERED_SHARE = (0.03, 0.15)
_FAN_MAX_ORDER = 40
# The widths of one stroke's grooves beside their mean: a quarter either way.
_FAN_GROOVE_WIDTHS = np.linspace(0.75, 1.25, 5)
# Fast mode draws the fan at half size on frames at least twice this.
_FAN_MIN_REDUCED_PX = 128
# The unevenness is drawn to one of this many steps of its range, so that a
# fan's rays share a few tabled spectra and do not each blur their own.
_FAN_JITTER_STEPS = 6
# And how narrow a groove is, likewise and once for the fan, so that what
# every order of a ray adds up to is tabled once for each pair of the two
# and not summed per ray.
_FAN_DUTY_STEPS = 5
# Path differences between neighbouring grooves the orders are tabled at:
# the spacing times the sine of the angle, up to the widest spacing allowed
# and half as far again for a stroke that much coarser than its cloth.
_FAN_PATHS_NM = np.arange(0.0, 75_000.0 + 1.0, 8.0)


@lru_cache(maxsize=(_FAN_JITTER_STEPS + 1) * (_FAN_DUTY_STEPS + 1))
def _fan_orders(jitter: float, duty: float) -> np.ndarray:
    """Light of every order together, by the path difference between neighbouring grooves.

    At a path difference ``u`` order ``m`` shows the wavelength ``u / m``,
    with a slit's share of the light, ``sinc^2(m * duty)`` for a groove
    ``duty`` of the spacing wide, over the ``m`` times longer stretch the
    order is spread along. The grooves of a stroke are not all one width,
    so the share is the mean over widths ``_FAN_GROOVE_WIDTHS`` of that
    one: grooves all alike would leave out every order the slit's dark
    places fall on, and what is left of the overlapping orders round such
    a gap is strongly coloured, as no wiped surface is that far out.
    ``(len(_FAN_PATHS_NM), 3)`` in linear light.
    """
    spectrum = _fan_spectrum(jitter)
    table = np.zeros((len(_FAN_PATHS_NM), 3))
    for order in range(1, _FAN_MAX_ORDER + 1):
        share = float(np.mean(np.sinc(order * duty * _FAN_GROOVE_WIDTHS) ** 2)) / order
        if share < 1e-5:
            continue
        for channel in range(3):
            table[:, channel] += share * np.interp(
                _FAN_PATHS_NM / order,
                _FAN_WAVELENGTHS_NM,
                spectrum[:, channel],
                left=0.0,
                right=0.0,
            )
    return table


@lru_cache(maxsize=_FAN_JITTER_STEPS + 1)
def _fan_spectrum(jitter: float) -> np.ndarray:
    """Sunlight's colour by wavelength, blurred by a grating ``jitter`` uneven.

    As a sensor's three channels take it
    (:func:`~surmentations.utils.spectral.sensor_rgb`).
    ``(len(_FAN_WAVELENGTHS_NM), 3)`` in linear light, summing to sunlight's
    white. Grooves whose spacing varies by a fraction ``jitter`` send one
    wavelength to a spread of angles that fraction wide, which is the same
    as a spread of wavelengths at one angle.
    """
    colours = sensor_rgb(_FAN_WAVELENGTHS_NM).astype(np.float64)
    step = float(_FAN_WAVELENGTHS_NM[1] - _FAN_WAVELENGTHS_NM[0])
    sigma = max(jitter * 550.0 / step, 1e-3)
    reach = int(np.ceil(3.0 * sigma))
    taps = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    taps /= taps.sum()
    blurred = np.stack(
        [np.convolve(colours[:, channel], taps, mode="same") for channel in range(3)], axis=-1
    )
    total = blurred.sum(axis=0)
    return blurred / np.maximum(total, 1e-9) * _SUNLIGHT_LINEAR


def slit_light(width_nm: np.ndarray, sine: np.ndarray) -> np.ndarray:
    """What one groove alone sends to each angle, for a sensor's three channels.

    A groove ``width_nm`` wide is a slit (by Babinet's principle a ridge or
    a fibre as wide is the same): it spreads each wavelength across itself
    as ``sinc^2(width * sine / wavelength)``, to a first dark place at
    ``wavelength / width``. The pattern has no orders and so no spectra,
    but its scale goes with the wavelength, so it is coloured weakly: white
    near the source, red where the blue has already fallen to its dark
    place, and blue past it. ``width_nm`` and ``sine`` broadcast; the
    result has a last axis of three, each channel 1 at the source.
    """
    reach = np.asarray(width_nm, dtype=np.float64)[..., None] * np.asarray(sine)[..., None]
    lit: np.ndarray = np.sinc(reach / RGB_WAVELENGTHS_NM.astype(np.float64)) ** 2
    return lit


@lru_cache(maxsize=1)
def _slit_table() -> tuple[np.ndarray, np.ndarray]:
    """One groove's light by ``width * sine / wavelength``, for a stroke's grooves together.

    :func:`slit_light` for one wavelength, averaged over the widths
    ``_FAN_GROOVE_WIDTHS`` of a stroke's grooves about their mean, tabled
    from 0 to 16: the argument, and the light there.
    """
    turns = np.linspace(0.0, 16.0, 4097)
    lit_by = np.mean([np.sinc(width * turns) ** 2 for width in _FAN_GROOVE_WIDTHS], axis=0)
    return turns, lit_by


def wipe_fan_texture(
    seed: int,
    spread_deg: float,
    spacing_range_um: tuple[float, float],
    reach_sine: float = 1.0,
    visible_from_sine: float = 0.0,
) -> tuple[np.ndarray, float]:
    """The fan of rays a wiped dome throws, as a strip of direction by sine of the angle.

    Each stroke of the cloth is a swath of grooves ``spacing`` apart, and
    throws one ray across them. At an angle ``theta`` off the source the ray
    shows, for every order ``m``, the wavelength ``spacing * sin(theta) / m``:
    one spectrum after another along it, blue end first, each twice as long
    as the last and so half as bright, until they overlap into the pale
    alternating pinks and greens of high orders and then into white. How
    many orders carry light is set by how narrow a groove is beside the
    spacing (a slit's envelope, ``sinc^2(m * width / spacing)``). Grooves in
    no order add what one groove sends alone, a streak with no spectra and
    little colour (:func:`slit_light`).

    The strokes lie side by side over the whole dome, so their rays tile
    the fan: it is an even field of light, brightest along its axis, and
    what differs from ray to ray is the colour. ``spacing_range_um`` is
    drawn from once, for the cloth; each stroke's spacing is some way off
    it, enough to put neighbouring rays in different colours at the same
    distance from the second order on. Nor is a ray one colour sequence
    all its length: each stretch of it is seen through its own stretch of
    the dome and thrown by the grooves there, whose spacing wanders
    across the width of a stroke.

    Returns the strip, ``(directions, _FAN_RADIAL_BINS, 3)`` float32 in
    linear light, and the angle in radians its first and last rows lie
    either side of the fan's axis. Its columns run evenly in the sine of
    the angle off the source, from 0 to ``reach_sine``. The light falls as
    the cosine of that angle, as the sunlight on the part of the dome it
    is seen through does. The strip is scaled to put its
    bright rays at 1, the ninetieth percentile of its light, where the
    sine is ``visible_from_sine`` or more: for a source outside the frame,
    that of the frame's nearest point, so that the fan's strength is that
    of what can be seen. The first order of a ray is a few times brighter
    than that.
    """
    rng = np.random.default_rng(seed)
    gap = 1.0 / rng.uniform(*_FAN_RAYS_PER_DEG)
    count = max(3, int(round(2.0 * spread_deg / gap)))
    gap = 2.0 * spread_deg / count
    offsets = (
        -spread_deg
        + (np.arange(count) + 0.5 + rng.uniform(-1.0, 1.0, count) * _FAN_RAY_DISPLACEMENT) * gap
    )
    widths = np.maximum(gap * rng.uniform(*_FAN_RAY_WIDTH, count), _FAN_RAY_MIN_WIDTH_DEG)
    # Even across the middle of the fan and fading to its sides, to an
    # eighth at the spread asked for: the strokes' directions lie about the
    # one the hand kept to.
    strengths = np.exp(
        rng.normal(0.0, _FAN_STRENGTH_SCATTER, count) - 0.5 * (offsets / (0.7 * spread_deg)) ** 4
    )
    fine, coarse = (float(np.log(bound)) for bound in spacing_range_um)
    # One cloth, one spacing, give or take: the take drifts slowly from
    # stroke to stroke, and each stroke is some way off that again. With
    # every stroke's grooves the same distance apart the rays would show
    # the same colour at the same distance and the colours lie in arcs
    # round the source; a wiped window in the sun shows none, each ray in
    # its own colours beside the next.
    knots = max(2, int(np.ceil(2.0 * spread_deg / _FAN_SPACING_DRIFT_DEG)) + 1)
    drift = np.interp(
        offsets,
        np.linspace(-spread_deg, spread_deg, knots),
        rng.normal(0.0, _FAN_SPACING_DRIFT, knots),
    )
    cloth_nm = 1000.0 * float(np.exp(rng.uniform(fine, coarse)))
    spacings_nm = cloth_nm * np.exp(drift + rng.normal(0.0, _FAN_SPACING_SCATTER, count))
    low, high = _FAN_SPACING_JITTER
    jitters = low + (high - low) * rng.integers(0, _FAN_JITTER_STEPS + 1, count) / _FAN_JITTER_STEPS
    # How wide a groove is beside the spacing is the fibre's doing and the
    # same for every stroke of one cloth. It sets how far out the fan
    # reaches, and strokes each with their own would leave the far end of
    # the fan to the few with the narrowest grooves, bright rays with dark
    # between them where a wiped window shows an even field.
    low, high = _FAN_GROOVE_DUTY
    duty = low + (high - low) * int(rng.integers(0, _FAN_DUTY_STEPS + 1)) / _FAN_DUTY_STEPS
    duties = np.full(count, duty)
    unordered = rng.uniform(*_FAN_UNORDERED_SHARE, count)

    sines = np.linspace(0.0, reach_sine, _FAN_RADIAL_BINS)
    # The spacing along each ray: a few values, joined by straight lines.
    steps = max(2, int(np.ceil(reach_sine / _FAN_SPACING_WANDER_SINE)) + 1)
    wander = rng.normal(0.0, _FAN_SPACING_WANDER, (count, steps))
    at = np.linspace(0.0, steps - 1.0, _FAN_RADIAL_BINS)
    before = np.minimum(at.astype(np.intp), steps - 2)
    along = wander[:, before] * (1.0 - (at - before)) + wander[:, before + 1] * (at - before)

    # Every ray's orders at once, from the table for grooves that uneven and
    # that narrow, read at the path difference each distance stands for: a
    # table to each pair of the two, and all the rays of a pair together.
    path = spacings_nm[:, None] * np.exp(along) * sines[None, :]
    ordered = np.zeros((count, _FAN_RADIAL_BINS, 3))
    for jitter, duty in {(float(a), float(b)) for a, b in zip(jitters, duties, strict=True)}:
        of_pair = np.flatnonzero((jitters == jitter) & (duties == duty))
        orders = _fan_orders(jitter, duty)
        for channel in range(3):
            ordered[of_pair, :, channel] = np.interp(
                path[of_pair], _FAN_PATHS_NM, orders[:, channel]
            )
    # Grooves out of order: one slit's light, the same along every ray since
    # the grooves are as wide in every stroke, to each ray's own share of
    # its ordered light.
    turns, lit_by = _slit_table()
    alone = np.stack(
        [
            np.interp(duty * cloth_nm * sines / float(wavelength), turns, lit_by)
            for wavelength in RGB_WAVELENGTHS_NM
        ],
        axis=-1,
    )
    ordered_light = ordered.mean(axis=(1, 2))
    gain = ordered_light / max(float(alone.mean()), 1e-9) * unordered / (1.0 - unordered)
    ordered += alone[None, :, :] * gain[:, None, None] * _SUNLIGHT_LINEAR
    rays = (ordered * (spacings_nm * strengths)[:, None, None]).astype(np.float32)

    half_span_deg = spread_deg + 3.0 * float(widths.max())
    bins = max(8, int(round(2.0 * half_span_deg * _FAN_BINS_PER_DEG)))
    angles = np.linspace(-half_span_deg, half_span_deg, bins)
    # Each ray onto the rows within three of its widths: the rest of the
    # strip has none of it.
    strip = np.zeros((bins, _FAN_RADIAL_BINS, 3), dtype=np.float32)
    per_deg = (bins - 1) / (2.0 * half_span_deg)
    for index in range(count):
        centre, sigma = float(offsets[index]), float(widths[index])
        low = max(0, int(np.floor((centre - 3.0 * sigma + half_span_deg) * per_deg)))
        high = min(bins, int(np.ceil((centre + 3.0 * sigma + half_span_deg) * per_deg)) + 1)
        across = np.exp(-0.5 * ((angles[low:high] - centre) / sigma) ** 2).astype(np.float32)
        strip[low:high] += across[:, None, None] * rays[index]
    # A ray is as soft along its length as across it: both are the patch of
    # the dome the lens gathers one pixel's light through, the aperture's
    # width at the dome's distance, which the widths above already stand for.
    soft = float(np.deg2rad(widths.mean())) / reach_sine * (_FAN_RADIAL_BINS - 1)
    if soft > 0.3:
        cv2.GaussianBlur(
            strip, (0, 1), soft, dst=strip, sigmaY=1e-6, borderType=cv2.BORDER_REPLICATE
        )
    # The part of the dome a direction is seen through is lit at the angle
    # it is seen off the sun: the light on it falls as the cosine, to
    # nothing at a right angle.
    strip *= np.sqrt(np.maximum(1.0 - sines**2, 0.0)).astype(np.float32)[None, :, None]
    first = int(np.searchsorted(sines, min(visible_from_sine, 0.9 * reach_sine)))
    seen = strip[:, first:]
    # The brightest channel, taken two at a time: a reduction over an axis
    # of three is several times slower.
    brightest = np.maximum(np.maximum(seen[..., 0], seen[..., 1]), seen[..., 2])
    peak = float(np.percentile(brightest, _FAN_LEVEL_PERCENTILE))
    if peak > 1e-12:
        strip /= np.float32(peak)
    return strip, float(np.deg2rad(half_span_deg))


def sine_off_source(
    point: tuple[float, float], source: tuple[float, float], shape: tuple[int, int], focal_px: float
) -> float:
    """Sine of the angle between where ``point`` and ``source`` are seen, both in pixels.

    The angle between the two directions, through a lens of ``focal_px``
    whose axis meets a frame of ``shape`` (height, width) at its middle. 1
    for a right angle and for anything past it.
    """
    centre = ((shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0)
    seen = np.array([point[0] - centre[0], point[1] - centre[1], focal_px])
    sun = np.array([source[0] - centre[0], source[1] - centre[1], focal_px])
    cosine = float(seen @ sun) / float(np.linalg.norm(seen) * np.linalg.norm(sun))
    return float(np.sqrt(max(0.0, 1.0 - cosine**2))) if cosine > 0.0 else 1.0


def add_wipe_fan(
    linear: np.ndarray,
    source: tuple[float, float],
    axis_angle: float,
    strip: np.ndarray,
    half_span: float,
    reach_sine: float,
    strength: float,
    focal_px: float,
) -> None:
    """Add the fan of :func:`wipe_fan_texture` to ``linear``, a frame in linear light.

    The rays leave the source both ways along ``axis_angle``, as a grating's
    orders do, so the strip is read at each pixel's direction from the
    source, folded onto half a turn, and at the sine of the angle between
    where the pixel looks and where the source is. That angle and not the
    distance on the sensor: a dome's surface faces the lens wherever the
    lens looks through it, so the angle the grooves there turn the sunlight
    by is the whole angle between the two directions,
    ``spacing * sin(angle) = m * wavelength``, and a sun far off the axis
    has its orders drawn out on the sensor as everything out there is. Past
    a right angle from the sun the dome is in its own shadow and there is
    no fan. Fast mode reads the strip at every other pixel each way and
    enlarges the result: the narrowest ray is a third of a degree across,
    two pixels and more of that grid from a few hundred pixels out.
    """
    if strength <= 1e-6:
        return
    height, width = linear.shape[:2]
    step = 2 if mode.fast() and min(height, width) >= 2 * _FAN_MIN_REDUCED_PX else 1
    rows, columns = -(-height // step), -(-width // step)
    # The centres of the blocks of pixels each sample stands for.
    source = (float(source[0]), float(source[1]))
    dy = ((np.arange(rows, dtype=np.float32) + 0.5) * step - 0.5 - source[1]).reshape(-1, 1)
    dx = ((np.arange(columns, dtype=np.float32) + 0.5) * step - 0.5 - source[0]).reshape(1, -1)
    across, down = np.broadcast_arrays(dx, dy)
    direction: np.ndarray = cv2.phase(across, down)  # radians, 0 to 2 pi
    # Folded to (-pi/2, pi/2] about the axis.
    direction -= np.float32(axis_angle - np.pi / 2.0)
    np.mod(direction, np.float32(np.pi), out=direction)
    direction -= np.float32(np.pi / 2.0)
    bins = strip.shape[0]
    direction += np.float32(half_span)
    direction *= np.float32((bins - 1) / (2.0 * half_span))
    # The sine of the angle off the source, from the two directions as
    # vectors: the pixel's, and the source's, each from the frame's middle
    # and the lens's focal length. It changes slowly over the frame, so it
    # is worked out at every fourth sample each way, a ring of samples
    # past the edges with it, and enlarged.
    coarse = 4 if min(rows, columns) >= 64 else 1
    sun_x = source[0] - (width - 1) / 2.0
    sun_y = source[1] - (height - 1) / 2.0
    sun_length = float(np.sqrt(sun_x**2 + sun_y**2 + focal_px**2))
    few_rows, few_columns = -(-rows // coarse) + 2, -(-columns // coarse) + 2
    # Where each coarse sample lies, in pixels from the frame's middle.
    seen_y = (
        ((np.arange(few_rows, dtype=np.float64) - 0.5) * coarse - 0.5 + 0.5) * step - 0.5
    ) - (height - 1) / 2.0
    seen_x = (
        ((np.arange(few_columns, dtype=np.float64) - 0.5) * coarse - 0.5 + 0.5) * step - 0.5
    ) - (width - 1) / 2.0
    cosine = (
        (seen_x * sun_x + focal_px**2)[None, :] + (seen_y * sun_y)[:, None]
    ) / (np.sqrt((seen_x**2 + focal_px**2)[None, :] + (seen_y**2)[:, None]) * sun_length)
    index = np.sqrt(np.maximum(1.0 - cosine**2, 0.0)) * (
        (_FAN_RADIAL_BINS - 1) / max(reach_sine, 1e-6)
    )
    # Past a right angle: off the end of the strip.
    index[cosine <= 0.0] = 2.0 * _FAN_RADIAL_BINS
    sine: np.ndarray = index.astype(np.float32)
    if coarse > 1:
        sine = cv2.resize(
            sine, (few_columns * coarse, few_rows * coarse), interpolation=cv2.INTER_LINEAR
        )
    sine = np.ascontiguousarray(sine[coarse : coarse + rows, coarse : coarse + columns])
    fan: np.ndarray = cv2.remap(
        strip,
        sine,
        direction,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    fan *= np.float32(strength)
    if step > 1:
        fan = cv2.resize(fan, (columns * step, rows * step), interpolation=cv2.INTER_LINEAR)[
            :height, :width
        ]
    linear += fan


# -- Dust on the dome, lit by the sun -----------------------------------------

# How far the dome is from the lens's entrance pupil, in millimetres: what a
# grain's disc is the aperture over.
_DOME_DISTANCE_MM = 25.0
# The half-width of the forward lobe a grain scatters into, in degrees, and
# the share of its light it sends evenly to all sides instead.
_DUST_FORWARD_DEG = (5.0, 14.0)
_DUST_EVEN_SHARE = (0.04, 0.15)
# The coarse grains' sizes are drawn from IEST-STD-CC1246's distribution:
# the number of particles over a diameter D, in micrometres, goes as
# 10^(-slope * log10(D)^2). The grains that show singly are taken to be
# those over the first diameter here, and none is over the second.
_DUST_SIZE_SLOPE = 0.926
_DUST_COARSE_UM = (50.0, 400.0)
# Dust is mostly too fine and too much to show grain by grain: it is drawn
# as an even veil. The grains counted are the coarse ones, whose discs show
# singly. Each carries the same light on average, so their share of the
# whole goes by their number: this many carry the first share, and however
# many there are, no more than the second.
_DUST_COARSE_REFERENCE = 3000
_DUST_COARSE_SHARE = 0.2
_DUST_COARSE_MAX_SHARE = 0.5
# No one disc adds more than this, as a multiple of what the whole veil adds
# where it is brightest: a small iris gathers a grain's light into a small
# disc, and past this it is a hole in the picture and no longer dust.
_DUST_DISC_CEILING = 0.5
# The discs are drawn on a grid coarse enough to give a disc this many
# samples across, and no coarser than this many pixels a sample.
_DUST_DISC_SAMPLES = 9.0
_DUST_MAX_REDUCTION = 8


def dust_scatter(
    height: int,
    width: int,
    source: tuple[float, float],
    focal_px: float,
    count: int,
    disc_px: float,
    seed: int,
    coarse_only: bool = False,
) -> np.ndarray:
    """Sunlight scattered into the lens by dust on the dome, ``(H, W, 3)`` float32.

    Two layers. Fine dust, too much of it to count, is an even veil. Over
    it lie ``count`` coarse grains on the part of the dome the frame looks
    through, each the aperture's disc ``disc_px`` across, its brightness
    its area, with sizes by the distribution of IEST-STD-CC1246 from 50
    micrometres up. Both go by how much a grain scatters
    through the angle between the sun and where it is seen: a forward lobe
    and a little to all sides. Dust is as white as the light on it: the
    sun's warm white.

    Scaled so that the veil and the grains together, the grain evened out,
    are 1 where they are brightest in the frame. The coarse grains' share
    of that goes by their number, so a few hundred are faint separate
    discs and a few thousand a mottle over the veil. ``coarse_only`` gives
    the coarse grains' discs alone and unscaled, for looking at them.
    """
    rng = np.random.default_rng(seed)
    step = int(np.clip(disc_px / _DUST_DISC_SAMPLES, 1, _DUST_MAX_REDUCTION))
    radius = max(0.5, 0.5 * disc_px / step)
    margin = int(np.ceil(radius)) + 1
    rows, columns = -(-height // step) + 2 * margin, -(-width // step) + 2 * margin
    # Where each grain is seen, on the coarse grid and past its edges by a
    # disc, so that a grain just out of frame still spreads into it.
    x = rng.uniform(0.0, columns, count)
    y = rng.uniform(0.0, rows, count)
    frame_x = (x - margin + 0.5) * step - 0.5
    frame_y = (y - margin + 0.5) * step - 0.5
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    seen = np.stack([frame_x - centre[0], frame_y - centre[1], np.full(count, focal_px)], axis=1)
    seen /= np.linalg.norm(seen, axis=1, keepdims=True)
    sun = np.array([source[0] - centre[0], source[1] - centre[1], focal_px])
    sun /= np.linalg.norm(sun)
    angle = np.arccos(np.clip(seen @ sun, -1.0, 1.0))
    lobe = np.deg2rad(rng.uniform(*_DUST_FORWARD_DEG))
    even = rng.uniform(*_DUST_EVEN_SHARE)
    scattered = (1.0 - even) / (1.0 + (angle / lobe) ** 2) ** 1.5 + even
    # Diameters by the cleanliness standard's distribution, whose share of
    # particles over D is 10^(-slope (log10(D)^2 - log10(smallest)^2)),
    # inverted for a share drawn evenly; brightness by area.
    smallest, largest = (float(np.log10(bound)) ** 2 for bound in _DUST_COARSE_UM)
    least = 10.0 ** (-_DUST_SIZE_SLOPE * (largest - smallest))
    over = least + rng.random(count) * (1.0 - least)
    diameter = 10.0 ** np.sqrt(smallest - np.log10(over) / _DUST_SIZE_SLOPE) / _DUST_COARSE_UM[0]
    # One plane: dust is as white as the light on it, and the frame's three
    # channels are that plane times the sun's colour.
    grains = np.zeros((rows, columns), dtype=np.float32)
    np.add.at(
        grains,
        (np.minimum(y.astype(np.intp), rows - 1), np.minimum(x.astype(np.intp), columns - 1)),
        (diameter**2 * scattered).astype(np.float32),
    )
    # Each grain as the aperture's disc.
    reach = int(np.ceil(radius))
    yy, xx = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    disc = np.clip(radius + 0.5 - np.hypot(yy, xx), 0.0, 1.0).astype(np.float32)
    disc /= float(disc.sum())
    veil: np.ndarray = cv2.filter2D(grains, -1, disc, borderType=cv2.BORDER_CONSTANT)
    veil = veil[margin : rows - margin, margin : columns - margin]
    if step > 1:
        veil = cv2.resize(
            veil, (veil.shape[1] * step, veil.shape[0] * step), interpolation=cv2.INTER_LINEAR
        )
    veil = np.ascontiguousarray(veil[:height, :width])
    colour = _SUNLIGHT_LINEAR.astype(np.float32)
    if coarse_only:
        return veil[..., None] * colour
    # The grains' level with the grain evened out, read small: what their
    # share of the light is a share of.
    small = cv2.resize(veil, (64, max(8, round(64 * height / width))), interpolation=cv2.INTER_AREA)
    evened = float(cv2.GaussianBlur(small, (0, 0), 3.0).max())
    share = min(_DUST_COARSE_SHARE * count / _DUST_COARSE_REFERENCE, _DUST_COARSE_MAX_SHARE)
    if evened > 1e-12:
        veil *= np.float32(share / evened)
        np.minimum(veil, np.float32(_DUST_DISC_CEILING), out=veil)
    else:
        share = 0.0
    # The fine dust: the same scattering, at every pixel of a coarse grid.
    grid_y = (np.arange(-(-height // 8), dtype=np.float64) + 0.5) * 8 - 0.5 - centre[1]
    grid_x = (np.arange(-(-width // 8), dtype=np.float64) + 0.5) * 8 - 0.5 - centre[0]
    cosine = (grid_x[None, :] * sun[0] + grid_y[:, None] * sun[1] + focal_px * sun[2]) / np.sqrt(
        grid_x[None, :] ** 2 + grid_y[:, None] ** 2 + focal_px**2
    )
    fine = (1.0 - even) / (1.0 + (np.arccos(np.clip(cosine, -1.0, 1.0)) / lobe) ** 2) ** 1.5 + even
    fine *= (1.0 - share) / float(fine.max())
    fine = cv2.resize(
        fine.astype(np.float32),
        (fine.shape[1] * 8, fine.shape[0] * 8),
        interpolation=cv2.INTER_LINEAR,
    )[:height, :width]
    veil += fine
    return veil[..., None] * colour


# -- Starbursts on the sun's glints -------------------------------------------

# A glint is a patch of the frame clipped white, this far up the scale in
# its darkest channel, as the frame is encoded. It is no wider or taller
# than the second figure and no smaller across than the third, both as
# shares of the frame's diagonal, and it fills this much of the box round
# it or more: a sky or a wall in the sun is larger, a noisy pixel smaller,
# and a thin clipped line is the edge of something. No more than this many
# are given a starburst, the largest first.
_GLINT_LEVEL = 0.94
_GLINT_MAX_EXTENT = 0.012
_GLINT_MIN_EXTENT = 0.0015
_GLINT_MIN_FILL = 0.45
_GLINT_MAX_COUNT = 16
# How wide a glint's starburst is drawn, as a share of the diagonal, and
# what of the aperture's pattern is drawn: a glint is fainter than the sun
# by what the chrome's curve spreads its light over, so only its spikes
# clear the scene, and the pattern is taken from this level up, with the
# second level, where the spikes leave the core, as full strength.
_GLINT_BURST_SIZE = 0.07
_GLINT_PATTERN_FLOOR = 0.07
_GLINT_PATTERN_FULL = 0.3


def find_glints(img: np.ndarray) -> list[tuple[float, float, float]]:
    """The small clipped highlights of a frame: the sun's image in chrome, glass and water.

    A curved shiny surface shows the sun as a point, far brighter than
    anything the exposure was set for, so it clips to white over a few
    pixels. Returns ``(x, y, size)`` for each, largest first and at most
    ``_GLINT_MAX_COUNT``: where it is, and how large beside the largest a
    glint may be, from 0 to 1. Clipped areas too large to be a point (sky, a
    sunlit wall) are left out, and so are single noisy pixels. White text
    burned into a frame is clipped and small and is taken for glints: a
    flare belongs before the overlay, as the lens is before it.
    """
    height, width = img.shape[:2]
    full = 255.0 if img.dtype == np.uint8 else 1.0
    # Every channel at the level or over it, in one pass.
    level = float(np.ceil(_GLINT_LEVEL * full)) if img.dtype == np.uint8 else _GLINT_LEVEL
    top = 255.0 if img.dtype == np.uint8 else 1e30
    clipped: np.ndarray = cv2.inRange(img, (level, level, level), (top, top, top))
    lit = cv2.countNonZero(clipped)
    if lit == 0:
        return []
    # Labels of sixteen bits where they are sure to do, which is three
    # times quicker: every patch has a pixel on its rim, so there are no
    # more patches than rim pixels.
    if lit >= 60_000:
        lit = cv2.countNonZero(cv2.subtract(clipped, cv2.erode(clipped, np.ones((3, 3), np.uint8))))
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        clipped, connectivity=8, ltype=cv2.CV_16U if lit < 60_000 else cv2.CV_32S
    )
    wide, tall = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    x, y = centroids[:, 0], centroids[:, 1]
    diagonal = float(np.hypot(height, width))
    largest = max(2.0, _GLINT_MAX_EXTENT * diagonal)
    smallest = _GLINT_MIN_EXTENT * diagonal
    kept = np.flatnonzero(
        (wide <= largest)
        & (tall <= largest)
        & (area >= smallest**2)
        & (area >= _GLINT_MIN_FILL * wide * tall)
    )
    kept = kept[kept > 0]
    kept = kept[np.argsort(-area[kept], kind="stable")][:_GLINT_MAX_COUNT]
    return [
        (float(x[index]), float(y[index]), float(min(1.0, np.sqrt(area[index]) / largest)))
        for index in kept
    ]


@lru_cache(maxsize=32)
def _glint_pattern(blades: int, size: int) -> np.ndarray:
    """The aperture's starburst for a glint ``size`` pixels across: its spikes alone.

    :func:`diffraction_starburst` reduced by area to twice that size, so
    that a spike a pixel wide is not lost between the samples of a small
    stamp, and taken from the level where only the spikes are left.
    """
    pattern = diffraction_starburst(max(blades, 3))
    side = int(min(pattern.shape[0], max(16, 2 * size)))
    small: np.ndarray = cv2.resize(pattern, (side, side), interpolation=cv2.INTER_AREA)
    small = (small - _GLINT_PATTERN_FLOOR) / (_GLINT_PATTERN_FULL - _GLINT_PATTERN_FLOOR)
    return np.clip(small, 0.0, 1.0).astype(np.float32)


def add_glint_starbursts(
    linear: np.ndarray,
    glints: list[tuple[float, float, float]],
    strength: float,
    blades: int,
    rotation: float,
) -> None:
    """Add the iris's starburst at each glint, to a frame in linear light.

    A glint is a small image of the sun in the picture, and the lens
    spreads it as it spreads the sun: the spikes are diffraction at the
    straight edges of the iris, each edge throwing light across itself.
    The iris is one, so every glint in the frame has the same spikes at
    the same angles, ``rotation``, as the sun's own starburst has: spikes
    that differ from glint to glint are something on the glints and not in
    the lens. Red is spread further than blue. ``strength`` is the light
    added where the spikes leave the largest glint; a smaller glint has
    less, and shorter spikes for it.
    """
    if not glints or strength <= 1e-6:
        return
    height, width = linear.shape[:2]
    size = max(9, int(round(_GLINT_BURST_SIZE * float(np.hypot(height, width)))) | 1)
    pattern = _glint_pattern(blades, size)
    centre = (pattern.shape[0] - 1) / 2.0
    half = (size - 1) / 2.0
    cos_r, sin_r = float(np.cos(rotation)), float(np.sin(rotation))
    planes = []
    for channel in range(3):
        per = centre / (half * float(RGB_WAVELENGTHS_NM[channel] / RGB_WAVELENGTHS_NM[1]))
        to_pattern = np.array(
            [
                [per * cos_r, -per * sin_r, per * half * (sin_r - cos_r) + centre],
                [per * sin_r, per * cos_r, -per * half * (sin_r + cos_r) + centre],
            ]
        )
        planes.append(
            cv2.warpAffine(
                pattern,
                to_pattern,
                (size, size),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            * np.float32(_SUNLIGHT_LINEAR[channel] * strength)
        )
    stamp = cv2.merge(planes)
    reach = size // 2
    for x, y, glint_size in glints:
        column, row = int(round(x)), int(round(y))
        left, top = max(0, column - reach), max(0, row - reach)
        right, bottom = min(width, column + reach + 1), min(height, row + reach + 1)
        if right <= left or bottom <= top:
            continue
        part = stamp[
            top - (row - reach) : bottom - (row - reach),
            left - (column - reach) : right - (column - reach),
        ]
        linear[top:bottom, left:right] += part * np.float32(0.4 + 0.6 * glint_size)


# The flare's broad light is drawn on a grid this many times coarser than the
# frame at most in fast mode, and never so coarse that the glare's core is
# under ten of its pixels: see `_broad_light`.
_BROAD_REDUCTION = 4
_BROAD_CORE_PX = 10.0
# Samples the coarse grid extends past the frame on every side, so that the
# enlargement interpolates at the frame's edge as it does inside it.
_BROAD_MARGIN = 2


def _broad_light(
    height: int,
    width: int,
    source: tuple[float, float],
    half_diag: float,
    halo_radius: float,
    veiling_colour: np.ndarray,
    halo_colour: np.ndarray,
    ir_colour: np.ndarray | None,
) -> np.ndarray:
    """Veiling glare, halo and infrared glow, ``(H, W, 3)`` float32, drawn small.

    All three are functions of the distance from the source that change over
    tens of pixels: the glare's core is 12% of the half-diagonal, 87 pixels on
    a 1024-pixel frame, the halo is no narrower than 5% of it. They are
    evaluated at the centres of blocks of four by four pixels and enlarged:
    a sixteenth of the transcendental functions, and within a quarter of a
    level of evaluating them at every pixel, that much only at the glare's
    very peak. The colours carry each term's weight.
    """
    core = 0.12 * half_diag
    reduction = int(min(_BROAD_REDUCTION, max(1.0, core / _BROAD_CORE_PX)))
    margin = _BROAD_MARGIN if reduction > 1 else 0
    work_h, work_w = -(-height // reduction) + 2 * margin, -(-width // reduction) + 2 * margin
    # Where on the frame each coarse sample sits, by the convention the
    # enlargement below reads them back with.
    ys = ((np.arange(work_h, dtype=np.float32) - margin + 0.5) * reduction - 0.5).reshape(-1, 1)
    xs = ((np.arange(work_w, dtype=np.float32) - margin + 0.5) * reduction - 0.5).reshape(1, -1)
    square = (xs - source[0]) ** 2 + (ys - source[1]) ** 2
    glare = 1.0 / (1.0 + square / (core * core))
    halo_width = max(0.05, halo_radius * 0.45)
    halo = np.exp(-((np.sqrt(square) / half_diag - halo_radius) ** 2) / (2 * halo_width**2))
    small = glare[..., None] * veiling_colour.astype(np.float32)
    small += halo[..., None] * halo_colour.astype(np.float32)
    if ir_colour is not None:
        ir_glow = 1.0 / (1.0 + square / ((core * 2.2) ** 2))
        small += ir_glow[..., None] * ir_colour.astype(np.float32)
    if reduction == 1:
        return small
    large = cv2.resize(
        small, (work_w * reduction, work_h * reduction), interpolation=cv2.INTER_LINEAR
    )
    edge = margin * reduction
    return np.ascontiguousarray(large[edge : edge + height, edge : edge + width])


def _add_compact_glow(
    canvas: np.ndarray, colour: np.ndarray, centre: tuple[float, float], width_px: float
) -> None:
    """Add ``exp(-(d / width_px) ** 2)`` about ``centre``, where it is not nothing.

    At three and a half widths the glow is five millionths of its peak, so
    it is evaluated in the square that far around its centre and not over
    the frame: a fourteenth of it for the window ghost on a 1024-pixel frame.
    """
    height, width = canvas.shape[:2]
    reach = 3.5 * width_px
    x0, x1 = max(0, int(centre[0] - reach)), min(width, int(centre[0] + reach) + 2)
    y0, y1 = max(0, int(centre[1] - reach)), min(height, int(centre[1] + reach) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    dy = (np.arange(y0, y1, dtype=np.float32) - centre[1]).reshape(-1, 1)
    dx = (np.arange(x0, x1, dtype=np.float32) - centre[0]).reshape(1, -1)
    glow = np.exp((dx * dx + dy * dy) * (-1.0 / (width_px * width_px)))
    canvas[y0:y1, x0:x1] += glow[..., None] * colour.astype(np.float32)


def _paste_channel(
    canvas: np.ndarray, patch: np.ndarray, channel: int, cx: float, cy: float
) -> None:
    """Add ``patch`` to one channel of ``canvas``, centred on ``(cx, cy)``, clipped to the frame."""
    size = patch.shape[0]
    half = size / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    h, w = canvas.shape[:2]
    dst_x0, dst_y0 = max(0, x0), max(0, y0)
    dst_x1, dst_y1 = min(w, x0 + size), min(h, y0 + size)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return
    src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
    src_x1, src_y1 = src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1, channel] += patch[src_y0:src_y1, src_x0:src_x1]


# A ghost this size, as a fraction of the image diagonal, adds its drawn
# strength at every pixel of its polygon; a larger one spreads the same light
# thinner, and a smaller one is not made brighter than this.
_GHOST_REFERENCE_SIZE = 0.04


def polygon_area(blades: int) -> float:
    """Area of the aperture polygon of :func:`polygon_distance`, circumradius 1.

    A circle for fewer than three blades, as there.
    """
    if blades < 3:
        return float(np.pi)
    return 0.5 * blades * float(np.sin(2.0 * np.pi / blades))


def _add_ghosts(
    linear: np.ndarray,
    ghosts: list[tuple[float, ...]],
    intensity: float,
    blades: int,
    blade_rotation: float,
    chroma_shift: float,
    lateral_ca: float,
    onion_rings: float,
    axis_angle: float,
    half_diag: float,
) -> None:
    """Add the ghost chain to ``linear``, a frame already in linear light.

    Each ghost is an image of the aperture, tinted by the residual
    reflectance of the coatings it bounced off and split chromatically,
    because that reflectance and the lens's magnification both vary with
    wavelength: each channel is drawn at a slightly different size and
    position, which is what fringes a real ghost with colour.

    A ghost carries a fixed amount of light however far it is defocused, so
    each channel's patch is scaled to hold the same total: the ghost's
    strength over the area of its polygon. A ring-shaped ghost then has that
    light at its rim and less inside, a filled one has it evenly, a larger
    one has it spread thinner and a stretched one is dimmer for its length,
    all without a rule for each. Brightness falls steeply with f-number
    (Hullin: I ~ f^-4), and each further pair of bounces costs another
    factor of the coating's residual reflectance, so the saturated
    high-order ghosts are also the dim ones.

    Drawn in linear light rather than on the sRGB-encoded canvas the rest
    of the flare is built on: decoding that canvas crushes faint values, so
    a ghost drawn on it was visible only where the glare under it lifted it.
    """
    cos_axis, sin_axis = float(np.cos(axis_angle)), float(np.sin(axis_angle))
    for (
        gx, gy, gsize, design_a, design_b, bounces, incidence,
        edge_gain, ghost_chroma, elongation, strength,
    ) in ghosts:
        size_px = max(8, int(round(gsize * half_diag * 2)))
        order_falloff = 0.45 ** (int(bounces) // 2 - 1)
        area_falloff = min(1.0, (_GHOST_REFERENCE_SIZE / max(gsize, 1e-6)) ** 2)
        level = strength * intensity * order_falloff * area_falloff
        colour = _SUNLIGHT_LINEAR * ghost_tint(design_a, design_b, incidence, int(bounces)) * level
        # The ghost's light, per channel, in pixels at full level: its
        # polygon at the drawn size.
        area = polygon_area(blades) * (size_px / 2.0) ** 2
        spread = chroma_shift + ghost_chroma
        for channel, chroma in enumerate((1.0 + spread, 1.0, 1.0 - spread)):
            scaled = max(8, int(round(size_px * chroma)))
            patch = aperture_image(
                scaled, blades, blade_rotation, edge_gain=edge_gain, onion_rings=onion_rings
            )
            patch = _stretch_along(patch, axis_angle, elongation)
            total = float(patch.sum())
            if total <= 1e-9:
                continue
            # Lateral chromatic aberration: the lens magnifies each
            # wavelength slightly differently, so an off-axis ghost's channels
            # land at slightly different *positions* along the flare axis as
            # well as at different sizes. Scaling alone fringes a rim
            # symmetrically; the shift is what puts warm colour on one edge
            # and cool on the other, which is how real ghosts read.
            shift = (chroma - 1.0) * lateral_ca * size_px
            _paste_channel(
                linear,
                patch * float(area * colour[channel] / total),
                channel,
                gx + shift * cos_axis,
                gy + shift * sin_axis,
            )


def off_frame_source(
    width: int, height: int, angle: float, reach_px: float
) -> tuple[float, float]:
    """A point ``reach_px`` past the frame's edge, along ``angle`` from its centre.

    ``angle`` is in image coordinates, y down, so ``(-pi, 0)`` is the upper
    half: ``-pi/2`` is straight up past the top edge and either end is level,
    past a side edge. Drawn uniformly over that range, about two thirds of
    such sources on a 16:9 frame are above it and a third beside it.
    """
    cx, cy = width / 2.0, height / 2.0
    cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
    to_side = cx / abs(cos_a) if abs(cos_a) > 1e-9 else float("inf")
    to_top = cy / abs(sin_a) if abs(sin_a) > 1e-9 else float("inf")
    along = min(to_side, to_top) + reach_px
    return (cx + along * cos_a, cy + along * sin_a)


def _add_dust(
    linear: np.ndarray,
    source: tuple[float, float],
    intensity: float,
    dust: tuple[float, int, float, int, float] | None,
) -> None:
    """Add the light off the dome's dust, if any was drawn, to a frame in linear light."""
    if dust is None:
        return
    strength, count, disc_px, seed, focal_px = dust
    height, width = linear.shape[:2]
    veil = dust_scatter(height, width, source, focal_px, count, disc_px, seed)
    veil *= np.float32(strength * intensity)
    linear += veil


class SunFlare(CameraTransform):
    """Compound, physically-motivated sun/light-source lens flare.

    Args:
        flare_position: ``(x, y)`` in normalized ``[0, 1]`` image coordinates,
            or ``None`` to pick a random position each call: in the upper
            half of the frame, where light sources typically appear, or
            outside it with ``off_frame_probability``. A position outside
            ``[0, 1]`` puts the source outside the frame, so that only its
            ghosts, the tail of its glare and any streaks reach the picture.
        off_frame_probability: when the position is random, the chance the
            source is placed outside the frame, past the top edge or the
            upper half of a side edge. A camera looking down at a road sees
            the sun out of frame more often than in it, and the flare it
            gets then is ghosts alone.
        off_frame_reach_range: how far past the frame's edge that source
            sits, along the line from the image centre, as a fraction of
            the half-diagonal.
        intensity_range: overall brightness multiplier for the whole flare.
        ghost_count_range: number of internal-reflection ghost copies.
        ghost_strength_range: how much light a ghost of the reference size
            (4% of the diagonal) adds, in linear light at an intensity of 1,
            drawn per ghost on a log scale. Each pair of surfaces reflects a
            different share of the light, so ghosts in one flare differ by
            an order of magnitude. A larger ghost spreads the same light
            thinner, as the square of its size, and a ring-shaped one
            gathers it at the rim.
        halo_radius_range: halo ring radius as a fraction of the image's
            half-diagonal.
        streak_probability: chance of rendering the iris-diffraction
            starburst.
        aperture_blades_range: number of aperture blades, drawn per call.
            Sets both the ghosts' polygonal shape and the starburst's spike
            count (N spikes for an even count, 2N for an odd one).
        dispersion_ring_probability: chance of rendering the rainbow
            diffraction ring.
        dispersion_ring_radius_range: its radius as a fraction of the image's
            half-diagonal.
        dispersion_ring_intensity_range: how strong the ring is. This is the
            vividly rainbow-edged annulus seen in strongly flared frames: a
            diffraction corona thrown by the aperture edge and by dust on the
            elements, whose radius scales *linearly with wavelength*, so it
            separates into spectral bands rather than being one tinted ring.
        onion_ring_range: depth of the concentric "onion ring" texture inside
            defocused highlights, left by the diamond-turned mould of a cheap
            aspherical element. A signature of small surveillance lenses; a
            ground element shows none.
        sensor_smear_probability: chance of rendering CCD vertical smear.
        sensor_smear_strength_range: how bright that column is.
        sensor_smear_width_range: its width in pixels. The classic full-height
            stripe through a bright light in older surveillance footage —
            charge leaking into the vertical shift register during transfer,
            so it is uniform down the whole column and hard-edged. Set the
            probability to 0 to model a CMOS camera, which smears differently
            (rolling-shutter skew) and not like this.
        scratch_count_range: number of scratch streaks from a scuffed dome or
            weather window. Distinct from the iris starburst: arbitrary
            angles, arbitrary count, unequal lengths — a scratch scatters
            light perpendicular to its own length, and no two scratches match.
        scratch_strength_range: how brightly those scratches scatter.
        wipe_fan_probability: chance of the fan of coloured rays a wiped
            dome throws. A cloth leaves swaths of fine, nearly parallel
            grooves along each stroke, and a swath is a diffraction
            grating: it throws a ray across its grooves, one spectrum after
            another along it, paling to pinks and greens where they overlap.
            The strokes lie side by side, so the fan is an even field of
            light whose colour changes from ray to ray and every few
            degrees along one. It leaves the source both ways and reaches
            across the frame, from a sun inside it or well outside, as far
            as a right angle from the sun.
        wipe_fan_strength_range: how much light the fan's bright rays
            add where the fan is in the frame, in linear light at an
            intensity of 1. A ray's first order is a few times that.
        wipe_fan_spread_range_deg: how far the rays' directions spread
            either side of the fan's axis, in degrees: how much the strokes
            of the cloth differ in direction. The axis is drawn through a
            random point of the frame, so that the fan is in the picture.
        wipe_groove_spacing_range_um: the spacing of the grooves a cloth
            leaves, in micrometres, drawn per call on a log scale; each
            stroke's is a tenth or so off it. It sets where the colours
            fall: green of the first order lies at ``asin(0.54 / spacing)``
            off the source, 12 degrees at 2.5 um and 3 at 10, with the
            orders that much closer together. At 2.5 um a ray is two or
            three long spectra; at 5 and over it is patches of pink and
            green a few degrees long, paling to white past the sixth
            order. So the colour reaches as far from the sun as the
            grooves are fine: 60 degrees and more at 3 um, 20 at 10.
        horizontal_fov_range_deg: the camera's field of view, drawn per
            call, which turns those angles into pixels and a sun's place
            past the frame's edge into how far off the axis it is. Where
            the scene's is known it is used in its place.
        dust_scatter_probability: chance the dome carries dust for the sun
            to light: a veil over the frame, brightest towards the sun,
            from a sun inside the frame or outside it.
        dust_scatter_strength_range: how much light the dust adds where it
            is brightest in the frame, in linear light at an intensity of 1.
        dust_grain_count_range: how many grains coarse enough to show
            singly lie on the part of the dome the frame looks through,
            drawn per call on a log scale. The fine dust, which is most of
            it, is an even veil whatever this is; a few hundred coarse
            grains are faint separate discs over it, and a few thousand a
            mottle that carries a fifth of the light or more.
        aperture_diameter_range_mm: the lens's entrance pupil, drawn per
            call. A grain is its disc: 2.5 mm, an open iris, spreads each
            over a twentieth of the frame's width, and 0.3 mm, an iris
            stopped down for the sun, over a hundred and fiftieth, a
            speckle.
        glint_starburst_probability: chance that the frame's glints, the
            sun's image in chrome and glass, each have the iris's
            starburst. They are the frame's own small patches clipped to
            white: a frame with none is left as it is. All have the spikes
            of the one iris, ``aperture_blades_range``'s, at the angle the
            sun's own starburst has. White text burned into a frame is
            clipped and small as well, so a flare belongs before the
            overlay, as the lens is.
        glint_starburst_strength_range: how much light the spikes add
            where they leave the largest glint, in linear light at an
            intensity of 1. A smaller glint's are fainter, and so shorter.
        ir_leak_probability: chance of rendering IR-cut leakage.
        ir_leak_strength_range: its strength. A day/night camera swings its
            IR-cut filter out at night and silicon stays sensitive past
            700 nm, so a hot source blooms magenta-red over a wider radius
            than the visible glare.
        window_ghost_probability: chance of a flat-window secondary ghost.
        window_ghost_offset_range: its displacement as a fraction of the
            half-diagonal. A plane protective window reflects a few percent at
            each face and returns a faint displaced copy of the source —
            **not** on the source-to-centre line, since the offset comes from
            the window's thickness and tilt rather than from the optical axis.
        lateral_chromatic_range: lateral chromatic aberration on the ghosts,
            as a fraction of a ghost's own size. The lens magnifies each
            wavelength slightly differently, so a ghost's channels land at
            different *positions* as well as different sizes — which is what
            puts warm colour on one edge of a ghost and cool on the other.
        chroma_shift_range: how far the red and blue channels of a ghost are
            scaled apart geometrically, which fringes its *edges* with colour.
        coating_wavelength_range: the wavelengths (nm) the lens's
            anti-reflection coatings are designed to cancel. A single-layer
            coating can only null one wavelength, so the residual reflection
            either side of it is strongly coloured — and since a ghost is a
            product of two such residuals, this is where its tint actually
            comes from. Real coatings cluster around the middle of the
            visible band, which is why flare ghosts run violet/amber/cyan
            rather than any hue at all.

    Targets:
        image

    Image types:
        uint8, float32
    """

    class InitSchema(BaseTransformInitSchema):
        """The arguments of ``SunFlare`` as Albumentations validates them: each
        range ordered low to high and within the bounds given here.
        """
        flare_position: tuple[float, float] | None
        off_frame_probability: float = Field(ge=0.0, le=1.0)
        off_frame_reach_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.5)),
        ]
        intensity_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 3.0)),
        ]
        ghost_count_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0, 12)),
        ]
        ghost_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1e-4, 2.0)),
        ]
        halo_radius_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]
        streak_probability: float = Field(ge=0.0, le=1.0)
        aperture_blades_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(3, 12)),
        ]
        dispersion_ring_probability: float = Field(ge=0.0, le=1.0)
        dispersion_ring_radius_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.05, 1.2)),
        ]
        dispersion_ring_intensity_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        lateral_chromatic_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]
        onion_ring_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]
        sensor_smear_probability: float = Field(ge=0.0, le=1.0)
        sensor_smear_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        sensor_smear_width_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.3, 40.0)),
        ]
        scratch_count_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0, 24)),
        ]
        scratch_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        wipe_fan_probability: float = Field(ge=0.0, le=1.0)
        wipe_fan_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        wipe_fan_spread_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(1.0, 60.0)),
        ]
        wipe_groove_spacing_range_um: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.8, 50.0)),
        ]
        horizontal_fov_range_deg: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(10.0, 170.0)),
        ]
        dust_scatter_probability: float = Field(ge=0.0, le=1.0)
        dust_scatter_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        dust_grain_count_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(10, 500_000)),
        ]
        aperture_diameter_range_mm: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.1, 10.0)),
        ]
        glint_starburst_probability: float = Field(ge=0.0, le=1.0)
        glint_starburst_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        ir_leak_probability: float = Field(ge=0.0, le=1.0)
        ir_leak_strength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 2.0)),
        ]
        window_ghost_probability: float = Field(ge=0.0, le=1.0)
        window_ghost_offset_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 0.5)),
        ]
        chroma_shift_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 0.15)),
        ]
        coating_wavelength_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(380.0, 750.0)),
        ]

    def __init__(
        self,
        flare_position: tuple[float, float] | None = None,
        off_frame_probability: float = 0.5,
        off_frame_reach_range: tuple[float, float] = (0.03, 0.5),
        intensity_range: tuple[float, float] = (0.8, 1.9),
        ghost_count_range: tuple[int, int] = (4, 10),
        ghost_strength_range: tuple[float, float] = (0.08, 0.8),
        halo_radius_range: tuple[float, float] = (0.15, 0.35),
        streak_probability: float = 0.75,
        aperture_blades_range: tuple[int, int] = (5, 9),
        dispersion_ring_probability: float = 0.45,
        dispersion_ring_radius_range: tuple[float, float] = (0.22, 0.6),
        dispersion_ring_intensity_range: tuple[float, float] = (0.10, 0.35),
        lateral_chromatic_range: tuple[float, float] = (0.05, 0.3),
        chroma_shift_range: tuple[float, float] = (0.01, 0.05),
        coating_wavelength_range: tuple[float, float] = (460.0, 620.0),
        onion_ring_range: tuple[float, float] = (0.0, 0.22),
        sensor_smear_probability: float = 0.25,
        sensor_smear_strength_range: tuple[float, float] = (0.05, 0.35),
        sensor_smear_width_range: tuple[float, float] = (1.5, 7.0),
        scratch_count_range: tuple[int, int] = (0, 7),
        scratch_strength_range: tuple[float, float] = (0.04, 0.3),
        ir_leak_probability: float = 0.3,
        ir_leak_strength_range: tuple[float, float] = (0.05, 0.3),
        window_ghost_probability: float = 0.35,
        window_ghost_offset_range: tuple[float, float] = (0.03, 0.14),
        wipe_fan_probability: float = 0.3,
        wipe_fan_strength_range: tuple[float, float] = (0.04, 0.3),
        wipe_fan_spread_range_deg: tuple[float, float] = (8.0, 40.0),
        wipe_groove_spacing_range_um: tuple[float, float] = (2.5, 10.0),
        horizontal_fov_range_deg: tuple[float, float] = (60.0, 100.0),
        dust_scatter_probability: float = 0.5,
        dust_scatter_strength_range: tuple[float, float] = (0.04, 0.3),
        dust_grain_count_range: tuple[int, int] = (200, 5000),
        aperture_diameter_range_mm: tuple[float, float] = (0.3, 2.5),
        glint_starburst_probability: float = 0.5,
        glint_starburst_strength_range: tuple[float, float] = (0.15, 0.6),
        p: float = 0.5,
    ):
        """Store the ranges; each argument is described in the class docstring."""
        super().__init__(p=p)
        self.flare_position = flare_position
        self.off_frame_probability = off_frame_probability
        self.off_frame_reach_range = off_frame_reach_range
        self.intensity_range = intensity_range
        self.ghost_count_range = ghost_count_range
        self.ghost_strength_range = ghost_strength_range
        self.halo_radius_range = halo_radius_range
        self.streak_probability = streak_probability
        self.aperture_blades_range = aperture_blades_range
        self.dispersion_ring_probability = dispersion_ring_probability
        self.dispersion_ring_radius_range = dispersion_ring_radius_range
        self.dispersion_ring_intensity_range = dispersion_ring_intensity_range
        self.lateral_chromatic_range = lateral_chromatic_range
        self.onion_ring_range = onion_ring_range
        self.sensor_smear_probability = sensor_smear_probability
        self.sensor_smear_strength_range = sensor_smear_strength_range
        self.sensor_smear_width_range = sensor_smear_width_range
        self.scratch_count_range = scratch_count_range
        self.scratch_strength_range = scratch_strength_range
        self.ir_leak_probability = ir_leak_probability
        self.ir_leak_strength_range = ir_leak_strength_range
        self.window_ghost_probability = window_ghost_probability
        self.window_ghost_offset_range = window_ghost_offset_range
        self.chroma_shift_range = chroma_shift_range
        self.coating_wavelength_range = coating_wavelength_range
        self.wipe_fan_probability = wipe_fan_probability
        self.wipe_fan_strength_range = wipe_fan_strength_range
        self.wipe_fan_spread_range_deg = wipe_fan_spread_range_deg
        self.wipe_groove_spacing_range_um = wipe_groove_spacing_range_um
        self.horizontal_fov_range_deg = horizontal_fov_range_deg
        self.dust_scatter_probability = dust_scatter_probability
        self.dust_scatter_strength_range = dust_scatter_strength_range
        self.dust_grain_count_range = dust_grain_count_range
        self.aperture_diameter_range_mm = aperture_diameter_range_mm
        self.glint_starburst_probability = glint_starburst_probability
        self.glint_starburst_strength_range = glint_starburst_strength_range

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Draw the source, the lens, and every artefact the flare will have.

        Ghost positions along the source-centre line, each ghost's coating
        pair and bounce count (its tint comes from thin-film interference),
        size, elongation and chromatic split; the starburst, the dispersion
        ring, and the artefacts of a surveillance housing: scratches, sensor
        smear, infrared leak and a window ghost.

        A random source is placed outside the frame with
        ``off_frame_probability``; a source off the sensor, however placed,
        has no smear. Each ghost's strength is drawn after everything older
        than it, the wiped dome's fan after that, the dome's dust after the
        fan and the starbursts on the frame's glints last, so a flare at a
        fixed position draws everything else exactly as it did before any
        of them.
        """
        height, width = params["shape"][:2]
        center = (width / 2.0, height / 2.0)
        half_diag = float(np.hypot(width, height)) / 2.0

        if self.flare_position is not None:
            fx, fy = self.flare_position
            source = (fx * width, fy * height)
        elif self.py_random.random() < self.off_frame_probability:
            source = off_frame_source(
                width,
                height,
                self.py_random.uniform(-np.pi, 0.0),
                self.py_random.uniform(*self.off_frame_reach_range) * half_diag,
            )
        else:
            fx = self.py_random.uniform(0.0, 1.0)
            fy = self.py_random.uniform(0.0, 0.5)
            source = (fx * width, fy * height)
        on_sensor = 0.0 <= source[0] < width and 0.0 <= source[1] < height

        intensity = self.py_random.uniform(*self.intensity_range)
        ghost_count = self.py_random.randint(*self.ghost_count_range)
        halo_radius = self.py_random.uniform(*self.halo_radius_range)
        draw_streaks = self.py_random.random() < self.streak_probability
        streak_angle = self.py_random.uniform(0, np.pi)

        # Angle of incidence at the internal surfaces grows with how far
        # off-axis the source sits, which blue-shifts the coatings' notch —
        # the reason ghosts from a source near the frame edge are tinted
        # differently from ones near the middle.
        offset = float(np.hypot(source[0] - center[0], source[1] - center[1]))
        incidence = 45.0 * min(1.0, offset / max(float(np.hypot(*center)), 1e-6))

        record_draw(
            intensity=intensity,
            ghost_count=ghost_count,
            halo_radius=halo_radius,
            incidence_deg=incidence,
            source_offset_frac=offset / max(float(np.hypot(*center)), 1e-6),
            draw_streaks=draw_streaks,
            off_frame=not on_sensor,
        )
        ghosts = []
        for _i in range(ghost_count):
            t = self.py_random.uniform(-0.9, 1.3)
            gx = center[0] + (source[0] - center[0]) * t
            gy = center[1] + (source[1] - center[1]) * t
            gsize = self.py_random.uniform(0.015, 0.085)
            # Each ghost is a bounce between two coated surfaces whose design
            # wavelengths differ, and higher-order ghosts bounce more times.
            # Both are drawn here; the resulting tint comes from thin-film
            # interference rather than from a random hue rotation, which is
            # why the palette stays in the narrow violet/amber/cyan band a
            # real coated lens produces instead of wandering the colour wheel.
            design_a = self.py_random.uniform(*self.coating_wavelength_range)
            design_b = self.py_random.uniform(*self.coating_wavelength_range)
            bounces = 2 * self.py_random.randint(1, 3)

            # No two ghosts in a real flare look alike, because each is formed
            # by a different pair of surfaces and so sits at a different
            # distance from focus with a different amount of aberration.
            # Three consequences, all visible in any real flare photograph:
            #
            #  - Some ghosts are filled discs and others are bright *rings*.
            #    A ghost close to focus images the iris as a solid patch; one
            #    far from focus concentrates its light at the rim, because
            #    spherical aberration throws the marginal rays outward.
            #  - The rings are the strongly coloured ones. Each bounce adds
            #    another pass of chromatic aberration, so the higher-order
            #    ghosts fringe hardest — this is where the rainbow-edged
            #    annulus in a real flare comes from.
            #  - Off-axis ghosts are *elongated*. Astigmatism stretches a
            #    point into a line whose orientation depends on the ray
            #    bundle's tilt, so the further along the axis a ghost sits,
            #    the less circular it is.
            #
            # Most ghosts are the filled kind, a soft-edged polygon whose rim
            # is only a little brighter than its middle, and a minority are
            # rings: more than half are drawn with a rim at most about twice
            # the fill, and one in five with one over four times it. The colour split
            # is a fringe a few percent of the ghost wide, growing with the
            # bounce count; split much further, the three channels separate
            # into three outlines, which no ghost shows.
            edge_gain = 0.05 + 2.5 * self.py_random.random() ** 4
            chroma = self.py_random.uniform(*self.chroma_shift_range) * (1.0 + 0.25 * bounces)
            elongation = 1.0 + self.py_random.uniform(0.0, 0.55) * abs(t)
            ghosts.append(
                (gx, gy, gsize, design_a, design_b, bounces, incidence,
                 edge_gain, chroma, elongation)
            )

        drawn: dict[str, Any] = {
            "source": source,
            "center": center,
            "intensity": intensity,
            "halo_radius": halo_radius,
            "ghosts": ghosts,
            "draw_streaks": draw_streaks,
            "streak_angle": streak_angle,
            "blade_rotation": self.py_random.uniform(0, 2 * np.pi),
            "chroma_shift": self.py_random.uniform(*self.chroma_shift_range),
            "glare_coating_nm": self.py_random.uniform(*self.coating_wavelength_range),
            "blades": self.py_random.randint(*self.aperture_blades_range),
            "ring_radius": self.py_random.uniform(*self.dispersion_ring_radius_range),
            # Width as a *fraction of the radius*, because that is what sets
            # how much the spectral bands overlap: the dispersion spreads the
            # ring over ~0.55x its radius across the visible band, so a ring
            # much narrower than that separates into hard primary arcs and one
            # much wider washes out to white. Real coronae sit in between.
            "ring_width": (
                self.py_random.uniform(*self.dispersion_ring_radius_range)
                * self.py_random.uniform(0.07, 0.18)
            ),
            "ring_intensity": (
                self.py_random.uniform(*self.dispersion_ring_intensity_range)
                if self.py_random.random() < self.dispersion_ring_probability
                else 0.0
            ),
            "lateral_ca": self.py_random.uniform(*self.lateral_chromatic_range),
            "onion_rings": self.py_random.uniform(*self.onion_ring_range),
            "smear_strength": (
                self.py_random.uniform(*self.sensor_smear_strength_range)
                if self.py_random.random() < self.sensor_smear_probability
                else 0.0
            ),
            "smear_width": self.py_random.uniform(*self.sensor_smear_width_range),
            "scratches": [
                (
                    self.py_random.uniform(0.0, np.pi),
                    self.py_random.uniform(0.05, 0.6) * half_diag,
                    self.py_random.uniform(*self.scratch_strength_range),
                )
                for _ in range(self.py_random.randint(*self.scratch_count_range))
            ],
            "ir_leak": (
                self.py_random.uniform(*self.ir_leak_strength_range)
                if self.py_random.random() < self.ir_leak_probability
                else 0.0
            ),
            "window_ghost_offset": (
                (
                    self.py_random.uniform(-1.0, 1.0)
                    * self.py_random.uniform(*self.window_ghost_offset_range)
                    * half_diag,
                    self.py_random.uniform(-1.0, 1.0)
                    * self.py_random.uniform(*self.window_ghost_offset_range)
                    * half_diag,
                )
                if self.py_random.random() < self.window_ghost_probability
                else None
            ),
        }
        # Smear is charge from the source's own saturated pixels, so a source
        # the sensor does not image has none.
        if not on_sensor:
            drawn["smear_strength"] = 0.0
        # How much light each ghost carries, on a log scale since the pairs
        # of surfaces that form them differ by orders of magnitude. Drawn
        # last: see the docstring.
        low, high = (float(np.log(bound)) for bound in self.ghost_strength_range)
        drawn["ghosts"] = [
            (*ghost, float(np.exp(self.py_random.uniform(low, high)))) for ghost in ghosts
        ]
        # The fan of a wiped dome and the dome's dust, drawn after everything
        # older than them. A flare asked for neither draws nothing for
        # either, so that it is the flare it was before there were any:
        # `SourceGlare`, which draws one for every lamp, asks for neither.
        drawn["wipe_fan"] = drawn["dust"] = None
        if self.wipe_fan_probability > 0.0 or self.dust_scatter_probability > 0.0:
            fov_deg = scene_fov(data, self.py_random.uniform(*self.horizontal_fov_range_deg))
            focal_px = (width / 2.0) / float(np.tan(np.deg2rad(fov_deg) / 2.0))
        if self.wipe_fan_probability > 0.0:
            fan = self.py_random.random() < self.wipe_fan_probability
            fan_strength = self.py_random.uniform(*self.wipe_fan_strength_range)
            if fan and fan_strength > 1e-6:
                drawn["wipe_fan"] = (
                    fan_strength,
                    # Its axis passes through a point of the frame: a fan
                    # that misses the picture is no fan to it.
                    float(
                        np.arctan2(
                            self.py_random.uniform(0.0, height) - source[1],
                            self.py_random.uniform(0.0, width) - source[0],
                        )
                    ),
                    self.py_random.uniform(*self.wipe_fan_spread_range_deg),
                    self.py_random.randrange(2**31),
                    focal_px,
                )
        if self.dust_scatter_probability > 0.0:
            dusty = self.py_random.random() < self.dust_scatter_probability
            dust_strength = self.py_random.uniform(*self.dust_scatter_strength_range)
            few, many = (float(np.log(bound)) for bound in self.dust_grain_count_range)
            if dusty and dust_strength > 1e-6:
                drawn["dust"] = (
                    dust_strength,
                    int(round(float(np.exp(self.py_random.uniform(few, many))))),
                    focal_px
                    * self.py_random.uniform(*self.aperture_diameter_range_mm)
                    / _DOME_DISTANCE_MM,
                    self.py_random.randrange(2**31),
                    focal_px,
                )
        # The starbursts on the frame's glints, after the dust and so last of
        # all; a flare asked for none draws nothing for them either.
        drawn["glint_starbursts"] = None
        if self.glint_starburst_probability > 0.0:
            glinting = self.py_random.random() < self.glint_starburst_probability
            glint_strength = self.py_random.uniform(*self.glint_starburst_strength_range)
            if glinting and glint_strength > 1e-6:
                drawn["glint_starbursts"] = glint_strength
        record_draw(
            wipe_fan=drawn["wipe_fan"] is not None,
            dust=drawn["dust"] is not None,
            glint_starbursts=drawn["glint_starbursts"] is not None,
        )
        return drawn

    def apply(
        self,
        img: np.ndarray,
        source: tuple[float, float],
        center: tuple[float, float],
        intensity: float,
        halo_radius: float,
        ghosts: list[tuple[float, ...]],
        draw_streaks: bool,
        streak_angle: float,
        blade_rotation: float,
        chroma_shift: float,
        glare_coating_nm: float,
        blades: int,
        ring_radius: float,
        ring_width: float,
        ring_intensity: float,
        lateral_ca: float,
        onion_rings: float,
        smear_strength: float,
        smear_width: float,
        scratches: list[tuple[float, float, float]],
        ir_leak: float,
        window_ghost_offset: tuple[float, float] | None,
        wipe_fan: tuple[float, float, float, int, float] | None = None,
        dust: tuple[float, int, float, int, float] | None = None,
        glint_starbursts: float | None = None,
        **params: Any,
    ) -> np.ndarray:
        """Accumulate the flare's light on a canvas and add it to the frame in linear light.

        Veiling glare, halo, dispersion ring, starburst, scratches, infrared
        glow, window ghost and sensor smear, in that order; the canvas is
        clipped and added as radiance, not painted over. The ghosts, the
        wiped dome's fan, the light off its dust and the starbursts on the
        frame's glints are added after it, in linear light.
        """
        height, width = img.shape[:2]
        # Fast mode keeps the flare's colours float32, and with them every
        # field they multiply; a float64 colour widens each one.
        fast = mode.fast()
        warm_white: np.ndarray = np.array(
            [255.0, 244.0, 214.0], dtype=np.float32 if fast else np.float64
        )
        half_diag = float(np.hypot(width, height)) / 2.0

        # 1 & 2. Veiling glare (broad haze around the source) and the halo ring
        #    left by a reflection off a single element. Both are radial about
        #    the source, so the distance field is built once and both live in
        #    one greyscale field — a flare has one colour, so there is no
        #    reason to carry three channels through the accumulation.
        # The distance field is wanted at every pixel by exact mode, and in
        # fast mode by the dispersion ring alone, which asks for it then.
        dist = None if fast else radial_distance(height, width, *source)
        # Veiling glare is scattering off imperfections, dust and coating
        # roughness inside the barrel, so its point-spread function is the
        # same heavy-tailed Lorentzian family used for lens grime in
        # ``lens/dirt.py`` — a bright core with a wide 1/r^2 skirt. The
        # previous ``(1 - r/r_max)^3`` ramp had no tail at all and, worse,
        # hit exactly zero at the far corner, putting a visible edge on the
        # glare where physically there is only a slow falloff.
        core = 0.12 * half_diag
        # The halo is light reflected from a *curved* element, so it is
        # imaged well out of focus and arrives as a broad, soft annulus. At
        # the previous width (2% of the half-diagonal) it rendered as a
        # crisp drawn ring — the single most artificial-looking part of the
        # flare — and at 0.6 it outshone the source itself, which no
        # single-surface reflection ever does.
        halo_width = max(0.05, halo_radius * 0.45)

        # Veiling glare is light scattered off every coated surface in the
        # barrel, so it carries the coatings' residual reflectance just as the
        # ghosts do — which is why the broad wash across a badly flared frame
        # is so often distinctly violet or amber rather than neutral white.
        # It is a single-pass scatter, not a two-bounce reflection, so the
        # tint is milder than a ghost's and is blended rather than applied
        # outright.
        glare_tint = ghost_tint(glare_coating_nm, glare_coating_nm, 0.0, bounces=2)
        veiling_colour = warm_white * (0.45 + 0.55 * glare_tint)

        if dist is None:
            # Everything broad and radial about the source in one small
            # field, the infrared glow of step 5b with it.
            canvas = _broad_light(
                height,
                width,
                source,
                half_diag,
                halo_radius,
                veiling_colour * 0.55,
                warm_white * 0.12,
                _IR_LEAK_COLOUR * ir_leak if ir_leak > 1e-3 else None,
            )
        else:
            glare = 1.0 / (1.0 + (dist / core) ** 2)
            halo = np.exp(-((dist / half_diag - halo_radius) ** 2) / (2 * halo_width**2))
            canvas = (glare * 0.55)[..., None] * veiling_colour
            canvas = canvas + (halo * 0.12)[..., None] * warm_white
            canvas = canvas.astype(np.float32)

        # 2b. Dispersion ring. The broad halo above is a reflection off a
        #     curved element and is essentially achromatic. The narrow,
        #     vividly rainbow-edged annulus in a real flare is a different
        #     thing: a **diffraction corona**, thrown by the aperture edge and
        #     by dust and coating texture on the elements. Its angular radius
        #     scales *linearly with wavelength*, so red lands on a visibly
        #     larger circle than blue and the ring separates into spectral
        #     bands.
        #
        #     That is why it has to be drawn per channel with a different
        #     radius rather than tinted: a single-radius ring multiplied by a
        #     colour is one coloured ring, which is not what dispersion looks
        #     like. It is also why the ring is narrow — the bands only
        #     resolve when the ring is thinner than the spread between them.
        if ring_intensity > 1e-3:
            profile = dispersion_ring_profile(ring_radius, ring_width)
            if dist is None:
                dist = radial_distance(height, width, *source)
            normalised = dist / half_diag
            index = np.clip(
                normalised * (_RING_LUT_SIZE / _RING_LUT_MAX_RADIUS), 0, _RING_LUT_SIZE - 1
            ).astype(np.int32)
            # The profile is normalised to a peak of 1, but the rest of the
            # canvas is accumulated on the same 0-255 scale as `warm_white`.
            canvas += profile[index] * (ring_intensity * float(warm_white.max()))

        # 3. The ghost chain is added last, in linear light, once the rest of
        #    the canvas has been decoded: see `_add_ghosts`.
        ghost_args = (
            ghosts, intensity, blades, blade_rotation, chroma_shift, lateral_ca, onion_rings,
            float(np.arctan2(source[1] - center[1], source[0] - center[0])), half_diag,
        )

        # 4. Iris-diffraction starburst through the source.
        if draw_streaks:
            burst_size = max(16, int(round(half_diag * 1.6)) | 1)
            _add_starburst(
                canvas,
                warm_white * 0.30,
                source,
                burst_size,
                blades,
                streak_angle,
            )

        # 5. Artefacts specific to how surveillance cameras are *built*, as
        #    opposed to the lens optics above. A CCTV camera looks through a
        #    weatherproof dome or window it does not control the cleanliness
        #    of, often runs an older CCD sensor, and switches its IR-cut
        #    filter out at night — and each of those leaves its own signature.

        # 5a. Scratches on the dome or window. A scratch is a cylindrical
        #     scatterer, throwing light perpendicular to its own length.
        add_scratch_streaks(canvas, warm_white * 0.35, source, scratches)

        # 5b. IR-cut leakage. A day/night camera swings its IR-cut filter out
        #     of the path at night, and silicon stays sensitive well past
        #     700 nm — so a hot source blooms in a band the Bayer filters all
        #     leak in, which reads as the magenta-red halo familiar from night
        #     surveillance stills. Rendered as its own broad glow rather than
        #     as a tint, because it has a different *extent* from the visible
        #     glare: IR scatters further.
        if ir_leak > 1e-3 and not fast:
            assert dist is not None
            ir_glow = 1.0 / (1.0 + (dist / (core * 2.2)) ** 2)
            canvas += ir_glow[..., None] * _IR_LEAK_COLOUR * ir_leak

        # 5c. Flat-window secondary ghost. A plane protective window reflects
        #     a few percent at each face, and the double bounce returns a faint
        #     displaced copy of the source. Unlike a lens ghost it does **not**
        #     lie on the source-to-centre line: its offset comes from the
        #     window's thickness and tilt, so it sits at an arbitrary angle
        #     close to the source.
        if window_ghost_offset is not None:
            ghost_x = source[0] + window_ghost_offset[0]
            ghost_y = source[1] + window_ghost_offset[1]
            if fast:
                _add_compact_glow(canvas, warm_white * 0.22, (ghost_x, ghost_y), core * 0.45)
            else:
                secondary = radial_distance(height, width, ghost_x, ghost_y)
                canvas += (
                    np.exp(-((secondary / (core * 0.45)) ** 2))[..., None] * warm_white * 0.22
                )

        # 5d. CCD vertical smear, applied last so it is not softened by
        #     anything else — the real artefact has hard edges because it is a
        #     charge-transfer effect, not an optical one.
        add_sensor_smear(canvas, warm_white * 0.85, source, smear_strength, smear_width)

        if fast:
            # The intensity and the scale to [0, 1] in one pass, clipped in
            # place: the same number to a rounding, and two frames fewer.
            canvas *= intensity / 255.0
            np.clip(canvas, 0.0, 1.0, out=canvas)
            linear, scale, is_integer = to_linear_unit(img)
            flare_linear = srgb_to_linear(canvas)
            flare_linear += linear
            _add_ghosts(flare_linear, *ghost_args)
            self._add_fan(flare_linear, source, intensity, wipe_fan)
            _add_dust(flare_linear, source, intensity, dust)
            if glint_starbursts is not None:
                add_glint_starbursts(
                    flare_linear, find_glints(img), glint_starbursts * intensity, blades,
                    streak_angle,
                )
            return from_linear_unit(flare_linear, scale, is_integer, img.dtype)
        canvas *= intensity

        # Flare is *added radiance*, and radiance only adds linearly. Summing
        # it onto gamma-encoded sRGB values lifts the mid-tones far too much
        # and compresses the highlights far too little, which is what makes
        # naive flare look like a translucent white decal laid over the photo
        # instead of light flooding the lens.
        linear, scale, is_integer = to_linear_unit(img)
        flare_linear = srgb_to_linear(np.clip(canvas / 255.0, 0.0, 1.0))
        lit = linear + flare_linear
        _add_ghosts(lit, *ghost_args)
        self._add_fan(lit, source, intensity, wipe_fan)
        _add_dust(lit, source, intensity, dust)
        if glint_starbursts is not None:
            add_glint_starbursts(
                lit, find_glints(img), glint_starbursts * intensity, blades, streak_angle
            )
        return from_linear_unit(lit, scale, is_integer, img.dtype)

    def _add_fan(
        self,
        linear: np.ndarray,
        source: tuple[float, float],
        intensity: float,
        wipe_fan: tuple[float, float, float, int, float] | None,
    ) -> None:
        """Add the wiped dome's fan, if one was drawn, to a frame in linear light."""
        if wipe_fan is None:
            return
        strength, axis_angle, spread_deg, seed, focal_px = wipe_fan
        height, width = linear.shape[:2]
        # The widest angle off the source in the frame is at one of its
        # corners, and the narrowest at its nearest point to the source.
        reach = max(
            sine_off_source((corner_x, corner_y), source, (height, width), focal_px)
            for corner_x in (0.0, width - 1.0)
            for corner_y in (0.0, height - 1.0)
        )
        nearest = sine_off_source(
            (min(max(source[0], 0.0), width - 1.0), min(max(source[1], 0.0), height - 1.0)),
            source,
            (height, width),
            focal_px,
        )
        strip, half_span = wipe_fan_texture(
            seed, spread_deg, self.wipe_groove_spacing_range_um, max(reach, 1e-3), nearest
        )
        add_wipe_fan(
            linear, source, axis_angle, strip, half_span, max(reach, 1e-3), strength * intensity,
            focal_px,
        )
