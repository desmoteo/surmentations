"""Video-codec artefacts, produced by actually encoding rather than approximating.

Why not JPEG
------------
Augmentation pipelines reach for JPEG compression to stand in for "the image
was compressed". For a surveillance stream that is the wrong artefact. A
stream is H.264 or H.265 at a low bitrate, and it fails differently in ways
that matter:

* **A deblocking filter runs inside the codec.** H.264 smooths its own block
  boundaries as part of decoding, so the result is not the hard 8x8 grid JPEG
  leaves — it is blocky *and* smeared, with the smearing strongest exactly
  where the blocking would have been.
* **Chroma is subsampled 4:2:0** and quantised separately, so colour degrades
  faster than luminance and bleeds across edges. Saturated reds suffer worst.
  Measured on the reference photograph at CRF 30: luminance keeps 0.73 of its
  fine detail while the chroma channels keep 0.24 and 0.33. (This is a
  property of *natural* content — on synthetic images with uncorrelated
  channels, chroma carries as much real high-frequency structure as luma and
  the gap closes, which is why the unit tests do not assert it.)
* **Rate control decides the damage, not a quality dial.** The encoder spends
  its bits where its own model says they matter, so a busy frame is
  quantised harder than a flat one — the artefact is content-dependent in a
  way a fixed quality setting is not.

Rather than approximate any of that, this transform **encodes the frame with
ffmpeg and decodes it back**. Everything above then comes out correct for
free, including the parts an approximation gets wrong.

Inter-frame damage
------------------
The other half of what a stream does to an image has no single-frame
equivalent at all: when a P-frame is lost, the decoder keeps displaying stale
macroblocks from an older reference while the rest of the picture updates, so
regions of the frame are *out of date* rather than merely degraded.

That is simulated here by compositing macroblock-aligned regions from a
second, much harder-quantised encode of the same frame. It is labelled a
stand-in and not presented as the real thing: genuine staleness needs the
previous frame, which a single image does not have. What it does reproduce
faithfully is the *spatial signature* — sharp macroblock-aligned boundaries
between regions of differing quality, which is what a detector actually trips
over.

A bit budget, and what noise does to it
---------------------------------------
A camera does not encode at a quality. It is given a bitrate, and its rate
control finds the quantiser that meets it. So what a frame looks like
depends on what is in it: a clean daylit frame meets the budget at a fine
quantiser, and the same scene at night, under the sensor's noise, does not.
Noise is detail to an encoder and the most expensive kind, since nothing
predicts it, and a frame of it costs several times a clean one at any
quality. The budget is the same, so the quantiser goes coarse and the
picture goes to blocks: the bitrate starvation of a night stream.

``bits_per_pixel_range`` asks for that. The frame is encoded at the finest
quantiser whose picture fits the budget drawn, found by trying the
encoder's own output. Put after ``SensorNoise`` in a pipeline, it does to a
noisy frame what a camera's encoder does.

A stream's quality also moves with its frames. A keyframe is coded whole and
the frames after it as changes to it, each to its own share of the budget,
and where the two are quantised unequally the picture sharpens and softens
once a keyframe interval: keyframe pulsing. A single frame is one moment of
that, and drawing the quantiser or the budget per frame from a range is how
a set of frames comes to hold all of them.

The sub-stream
--------------
Most cameras send two streams: the main one at the sensor's resolution, for
recording, and a sub-stream at a quarter or a ninth of the pixels, for the
live wall and very often for the analytics. ``substream_scale_range`` makes
the frame one: reduced by the camera's scaler before it is encoded, and
enlarged again after, as whatever displays or analyses it does. A target a
dozen pixels tall in the main stream is four in the sub-stream before the
codec has touched it.

Cost
----
Two ffmpeg subprocesses per call, 150 ms or so, nearly all of it starting
them. That is expensive next to the array operations elsewhere in this
library, so keep ``p`` low rather than paying it on every sample, or install
PyAV (``pip install surmentations[codec]``): the frame is then encoded in
this process, in 10 ms for H.264 at 512 pixels, and for H.264 it is the same
frame to the byte. See :mod:`surmentations.camera._inprocess`.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from typing import Annotated, Any

import cv2
import numpy as np
from albumentations.core.pydantic import check_range_bounds, nondecreasing
from albumentations.core.transforms_interface import BaseTransformInitSchema
from pydantic import AfterValidator, Field

from surmentations import mode
from surmentations.base import CameraTransform
from surmentations.camera import _inprocess
from surmentations.diagnostics import record_draw

# H.264 and H.265 both code in 16x16 macroblocks (H.265 calls them coding
# tree units and allows larger, but 16 is the common denominator and is what
# the visible block grid lands on).
MACROBLOCK_PX = 16

_CODECS = {"h264": "libx264", "h265": "libx265"}


@lru_cache(maxsize=1)
def ffmpeg_path() -> str | None:
    """Location of the ffmpeg binary, or ``None`` if it is not installed."""
    return shutil.which("ffmpeg")


def codec_available(encoder: str = "libx264") -> bool:
    """Whether there is any way here to encode with ``encoder``.

    The ``ffmpeg`` binary, or PyAV in this process.
    """
    return ffmpeg_path() is not None or _inprocess.has_encoder(encoder)


# Whether PyAV has been seen to give the binary's frame on this installation,
# by encoder: absent until it has been tried.
_inprocess_is_binary: dict[str, bool] = {}


def reproduces_binary(encoder: str) -> bool:
    """Whether encoding in this process gives the ``ffmpeg`` binary's frame.

    Tried once per encoder on a small frame at two qualities and not assumed:
    it rests on two builds of FFmpeg agreeing. See
    :mod:`surmentations.camera._inprocess`.
    """
    if encoder not in _inprocess_is_binary:
        probe = np.random.default_rng(0).integers(0, 256, (12, 16, 3), dtype=np.uint8)
        probe = np.ascontiguousarray(np.kron(probe, np.ones((4, 4, 1), dtype=np.uint8)))
        same = True
        for crf in (24, 38):
            ours = _inprocess.roundtrip(probe, encoder, crf)
            theirs = _binary_roundtrip(probe, encoder, crf)
            if ours is None or theirs is None or not np.array_equal(ours, theirs):
                same = False
        _inprocess_is_binary[encoder] = same
    return _inprocess_is_binary[encoder]


def use_inprocess(encoder: str) -> bool:
    """Whether a frame is to be encoded in this process and not by the binary.

    Where PyAV has ``encoder`` and one of: there is no binary; the mode is
    fast (:mod:`surmentations.mode`); or PyAV gives the binary's frame
    here, so that it is the reference by another route.
    """
    if not _inprocess.has_encoder(encoder):
        return False
    return ffmpeg_path() is None or mode.fast() or reproduces_binary(encoder)


def _run_roundtrip(rgb: np.ndarray, encoder: str, crf: int) -> np.ndarray | None:
    """Encode one frame and decode it back. ``None`` on failure."""
    height, width = rgb.shape[:2]
    # Codecs need even dimensions for 4:2:0 chroma; pad and crop back.
    pad_h, pad_w = height % 2, width % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    out = None
    if use_inprocess(encoder):
        out = _inprocess.roundtrip(np.ascontiguousarray(rgb), encoder, crf)
    if out is None:
        out = _binary_roundtrip(rgb, encoder, crf)
    return None if out is None else np.ascontiguousarray(out[:height, :width])


def _binary_roundtrip(rgb: np.ndarray, encoder: str, crf: int) -> np.ndarray | None:
    """Encode one frame of even size with the ffmpeg binary and decode it back."""
    binary = ffmpeg_path()
    if binary is None:
        return None
    padded_h, padded_w = rgb.shape[:2]

    encode = [
        binary, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{padded_w}x{padded_h}", "-i", "pipe:0",
        "-c:v", encoder, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-frames:v", "1", "-f", "matroska", "pipe:1",
    ]
    decode = [
        binary, "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]

    try:
        encoded = subprocess.run(
            encode, input=rgb.tobytes(), capture_output=True, timeout=60, check=True
        ).stdout
        decoded = subprocess.run(
            decode, input=encoded, capture_output=True, timeout=60, check=True
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None

    expected = padded_h * padded_w * 3
    if len(decoded) < expected:
        return None
    return np.frombuffer(decoded[:expected], dtype=np.uint8).reshape(padded_h, padded_w, 3)


# The network abstraction layer unit types that carry a picture's own data,
# by encoder: coded slices. Parameter sets and the encoder's note of its
# settings (x264 writes several hundred bytes of it into the first packet)
# are no part of what a picture costs a running stream.
_PICTURE_UNITS = {"libx264": frozenset(range(1, 6)), "libx265": frozenset(range(0, 32))}
_BINARY_STREAMS = {"libx264": "h264", "libx265": "hevc"}


def picture_bits(stream: bytes, encoder: str) -> int:
    """Bits of ``stream``, an Annex B byte stream, that are the picture's slices."""
    kinds = _PICTURE_UNITS[encoder]
    total = 0
    units = stream.split(b"\x00\x00\x01")[1:]
    for unit in units:
        if not unit:
            continue
        kind = unit[0] & 0x1F if encoder == "libx264" else (unit[0] >> 1) & 0x3F
        if kind in kinds:
            total += len(unit.rstrip(b"\x00"))
    return 8 * total


def _binary_stream(rgb: np.ndarray, encoder: str, crf: int) -> bytes | None:
    """The stream of one frame of even size as the ffmpeg binary writes it."""
    binary = ffmpeg_path()
    if binary is None:
        return None
    height, width = rgb.shape[:2]
    command = [
        binary, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-i", "pipe:0",
        "-c:v", encoder, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-frames:v", "1", "-f", _BINARY_STREAMS[encoder], "pipe:1",
    ]
    try:
        return subprocess.run(
            command, input=rgb.tobytes(), capture_output=True, timeout=60, check=True
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None


def frame_bits(rgb: np.ndarray, encoder: str, crf: int) -> int | None:
    """What one frame costs at ``crf``, in bits of picture. ``None`` on failure."""
    height, width = rgb.shape[:2]
    pad_h, pad_w = height % 2, width % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    stream = None
    if _inprocess.has_encoder(encoder):
        stream = _inprocess.encoded(np.ascontiguousarray(rgb), encoder, crf)
    if stream is None:
        stream = _binary_stream(rgb, encoder, crf)
    return None if stream is None else picture_bits(stream, encoder)


def crf_for_budget(rgb: np.ndarray, encoder: str, budget_bits: float) -> int | None:
    """The finest quantiser at which ``rgb`` costs ``budget_bits`` or less.

    What rate control settles on. A frame's cost falls by about half for
    every six steps of the rate factor, so two encodes place it to within a
    step or two and a walk from there finds it exactly: four or five encodes
    as a rule, where bisection takes six. 51, the coarsest there is, for a
    frame that no quantiser fits. ``None`` if the encoder fails.
    """
    costs: dict[int, int] = {}

    def cost(crf: int) -> int | None:
        """The frame's cost at ``crf``, encoded once."""
        if crf not in costs:
            bits = frame_bits(rgb, encoder, crf)
            if bits is None:
                return None
            costs[crf] = bits
        return costs[crf]

    crf = 30
    for _ in range(2):
        bits = cost(crf)
        if bits is None:
            return None
        step = 6.0 * float(np.log2(max(bits, 1) / max(budget_bits, 1.0)))
        nearer = int(np.clip(round(crf + step), 0, 51))
        if nearer == crf:
            break
        crf = nearer
    while True:
        bits = cost(crf)
        if bits is None:
            return None
        if bits > budget_bits:
            if crf == 51:
                return 51
            crf += 1
            continue
        if crf == 0:
            return 0
        finer = cost(crf - 1)
        if finer is None:
            return None
        if finer > budget_bits:
            return crf
        crf -= 1


class VideoCodecArtifacts(CameraTransform):
    """H.264/H.265 compression at a target quality, encoded for real.

    Args:
        codec: ``"h264"`` or ``"h265"``. H.265 holds detail better at the same
            bitrate but its artefacts are smoother and larger-scale, so the
            two do not look alike at matched quality.
        crf_range: constant-rate-factor range. Lower is better quality; 23 is
            the x264 default, and surveillance streams commonly run 28-38.
        bits_per_pixel_range: the stream's budget for this frame, in bits
            per pixel of the frame as encoded, drawn per call on a log
            scale; ``None`` (the default) for none, and the quality drawn
            from ``crf_range``. With a budget, the frame is encoded at the
            finest quantiser that fits it, as a camera's rate control does,
            so what is in the frame decides how it looks: a noisy frame
            costs several times a clean one and comes out that much
            coarser. A 1080p stream at 2 to 4 Mbit/s and 25 frames a second
            has 0.04 to 0.08 bits a pixel for an average frame and several
            times that for a keyframe; 0.1 to 0.6 is a keyframe of such a
            stream, and under 0.1 a starved one. It costs four or five more encodes.
        substream_scale_range: the size of the stream encoded, as a fraction
            of the frame's, drawn per call: 1 for the main stream, 0.5 or
            0.33 for a sub-stream of a quarter or a ninth of the pixels. The
            frame is reduced before it is encoded and enlarged to its own
            size after.
        substream_probability: chance the frame is from the sub-stream and
            that range is drawn from; otherwise it is the main stream's, at
            its own size. For a set of frames from cameras some of which
            are read by their sub-stream.
        stale_block_probability: chance of simulating a lost reference frame.
        stale_block_fraction_range: fraction of the frame left stale when that
            happens.
        stale_crf_delta_range: how much worse the stale regions are, in CRF
            points.

    Targets:
        image

    Image types:
        uint8, float32
    """

    class InitSchema(BaseTransformInitSchema):
        """The arguments of ``VideoCodecArtifacts`` as Albumentations validates them: each
        range ordered low to high and within the bounds given here.
        """
        codec: str
        crf_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0, 51)),
        ]
        stale_block_probability: float = Field(ge=0.0, le=1.0)
        stale_block_fraction_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.0, 1.0)),
        ]
        stale_crf_delta_range: Annotated[
            tuple[int, int],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0, 40)),
        ]
        bits_per_pixel_range: (
            Annotated[
                tuple[float, float],
                AfterValidator(nondecreasing),
                AfterValidator(check_range_bounds(0.005, 8.0)),
            ]
            | None
        )
        substream_scale_range: Annotated[
            tuple[float, float],
            AfterValidator(nondecreasing),
            AfterValidator(check_range_bounds(0.1, 1.0)),
        ]
        substream_probability: float = Field(ge=0.0, le=1.0)

    def __init__(
        self,
        codec: str = "h264",
        crf_range: tuple[int, int] = (26, 40),
        stale_block_probability: float = 0.25,
        stale_block_fraction_range: tuple[float, float] = (0.03, 0.25),
        stale_crf_delta_range: tuple[int, int] = (8, 18),
        bits_per_pixel_range: tuple[float, float] | None = None,
        substream_scale_range: tuple[float, float] = (1.0, 1.0),
        substream_probability: float = 1.0,
        p: float = 0.5,
    ):
        """Store the settings; each argument is described in the class docstring.

        Raises ``ValueError`` for a codec other than ``"h264"`` or ``"h265"``,
        and ``RuntimeError`` where there is neither the ``ffmpeg`` binary nor
        PyAV to encode with: this transform does not approximate a codec.
        """
        super().__init__(p=p)
        if codec not in _CODECS:
            raise ValueError(f"codec must be one of {sorted(_CODECS)}, got {codec!r}")
        if not codec_available(_CODECS[codec]):
            raise RuntimeError(
                "VideoCodecArtifacts needs the `ffmpeg` binary on PATH or PyAV, which is "
                "how it produces real H.264/H.265 artefacts instead of approximating them. "
                "Install one (apt install ffmpeg / brew install ffmpeg, or "
                "pip install surmentations[codec]), or use "
                "albumentations' ImageCompression if JPEG artefacts are acceptable — "
                "note they are a different artefact, not a weaker version of this one."
            )
        self.codec = codec
        self.crf_range = crf_range
        self.stale_block_probability = stale_block_probability
        self.stale_block_fraction_range = stale_block_fraction_range
        self.stale_crf_delta_range = stale_crf_delta_range
        self.bits_per_pixel_range = bits_per_pixel_range
        self.substream_scale_range = substream_scale_range
        self.substream_probability = substream_probability

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Draw the quality, and whether and how much of the frame is left stale.

        Returns the ``crf``, how much harder the stale regions are coded
        (``stale_delta``), the ``stale_fraction`` (0 when no reference is
        lost), a ``block_seed`` that decides which macroblocks are stale,
        and after those, so that they are drawn as they were before there
        was either, the bit budget (``None`` without one) and the
        sub-stream's scale.
        """
        del data
        crf = self.py_random.randint(*self.crf_range)
        stale = self.py_random.random() < self.stale_block_probability
        drawn = {
            "crf": crf,
            "stale_delta": self.py_random.randint(*self.stale_crf_delta_range),
            "stale_fraction": (
                self.py_random.uniform(*self.stale_block_fraction_range) if stale else 0.0
            ),
            "block_seed": self.py_random.randint(0, 2**31 - 1),
            "bits_per_pixel": None,
        }
        if self.bits_per_pixel_range is not None:
            low, high = (float(np.log(bound)) for bound in self.bits_per_pixel_range)
            drawn["bits_per_pixel"] = float(np.exp(self.py_random.uniform(low, high)))
        scale = self.py_random.uniform(*self.substream_scale_range)
        sub = self.py_random.random() < self.substream_probability
        drawn["substream_scale"] = scale if sub else 1.0
        return drawn

    def apply(
        self,
        img: np.ndarray,
        crf: int,
        stale_delta: int,
        stale_fraction: float,
        block_seed: int,
        bits_per_pixel: float | None = None,
        substream_scale: float = 1.0,
        **params: Any,
    ) -> np.ndarray:
        """Encode the frame and decode it back; leave whole macroblocks stale if drawn.

        A sub-stream is reduced first and enlarged after. With a bit budget
        the quality is the finest that fits it. The stale regions come from
        a second, harder encode of the same frame. If the encoder fails the
        input is returned unchanged: substituting another artefact would put
        it in a training set under this name.
        """
        is_integer = np.issubdtype(img.dtype, np.integer)
        rgb = img if is_integer else np.clip(img * 255.0, 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)
        full_height, full_width = rgb.shape[:2]
        reduced = substream_scale < 0.999
        if reduced:
            # A camera's scaler averages the pixels it drops.
            size = (
                max(16, int(round(full_width * substream_scale))),
                max(16, int(round(full_height * substream_scale))),
            )
            rgb = np.ascontiguousarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))

        encoder = _CODECS[self.codec]
        if bits_per_pixel is not None:
            budget = bits_per_pixel * rgb.shape[0] * rgb.shape[1]
            fitted = crf_for_budget(rgb, encoder, budget)
            if fitted is None:
                return img
            crf = fitted
            record_draw(crf_for_budget=crf)
        stale_crf = min(51, crf + stale_delta)
        compressed = _run_roundtrip(rgb, encoder, crf)
        if compressed is None:
            # ffmpeg vanished or failed mid-run. Returning the input unchanged
            # is the only honest option: silently substituting JPEG would put a
            # different artefact in the training set under this transform's name.
            return img

        if stale_fraction > 1e-3:
            stale = _run_roundtrip(rgb, encoder, stale_crf)
            if stale is not None:
                height, width = rgb.shape[:2]
                rows = (height + MACROBLOCK_PX - 1) // MACROBLOCK_PX
                cols = (width + MACROBLOCK_PX - 1) // MACROBLOCK_PX
                rng = np.random.default_rng(block_seed)
                # Whole macroblocks, because that is the granularity a decoder
                # actually holds stale — the hard block-aligned boundary is the
                # part a detector trips over.
                keep_stale = rng.random((rows, cols)) < stale_fraction
                mask = np.kron(keep_stale, np.ones((MACROBLOCK_PX, MACROBLOCK_PX), dtype=bool))
                mask = mask[:height, :width]
                compressed = np.where(mask[..., None], stale, compressed)

        if reduced:
            compressed = cv2.resize(
                compressed, (full_width, full_height), interpolation=cv2.INTER_LINEAR
            )
        if is_integer:
            return compressed.astype(img.dtype)
        return (compressed.astype(np.float32) / 255.0).astype(img.dtype)
