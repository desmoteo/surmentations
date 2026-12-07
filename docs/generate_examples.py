"""Render a spread of parameter values per transform into docs/examples/.

Run with: .venv/bin/python docs/generate_examples.py

Each effect gets one image per severity level (1-5), because severity is this
library's own variability axis: it moves the *physical* driver of an effect —
a precipitation rate, an extinction coefficient, how much grime is on the
glass — and lets everything else follow from that.

On top of the ladder, each variant re-rolls the knobs severity deliberately
leaves alone. Severity describes the **weather**; it says nothing about where
the camera points, what lens is on it, or what happens to be on the glass, and
those change the picture just as much:

* where the sun sits relative to the frame, which relocates the whole ghost
  chain and changes each ghost's angle of incidence (hence its coating tint),
* how far the camera is tilted down, which is what makes rain streaks splay
  and which decides which surfaces collect snow,
* which deposits are on the lens, which sets the colour of the grime,
* how much glass the frame spans, which decides how many droplets are large
  enough to beat contact-line pinning and run.

Without that second axis, five images per effect differ only by RNG seed
within one set of ranges, and every row reads as five takes of one picture.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

# Run as a script, this file's own directory is on the path and the repo root
# is not, so `docs.gallery` would not resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docs.gallery import networks, save  # noqa: E402
from surmentations.atmosphere import GroundFog, HeatShimmer, LocalPlumes, NightInsects
from surmentations.atmosphere.fog import RandomFog
from surmentations.atmosphere.night_fog import NightFog
from surmentations.atmosphere.night_rain import NightRain
from surmentations.atmosphere.night_snow import NightSnow
from surmentations.atmosphere.rain import MIN_RAIN_RATE_MM_H, RandomRain
from surmentations.atmosphere.snow import RandomSnow
from surmentations.camera import (
    AcFlicker,
    AnalogVideoArtifacts,
    CameraVibration,
    DemosaicArtifacts,
    EdgeEnhancement,
    ExposureTransient,
    IrCutFilterFault,
    MountShift,
    NightColorMode,
    NightIrMode,
    OnScreenOverlay,
    RollingShutter,
    SensorNoise,
    SubjectMotion,
    TemporalDenoiseArtifacts,
    TransmissionFaults,
    VideoCodecArtifacts,
    WdrToneMapping,
)
from surmentations.camera.codec import ffmpeg_path
from surmentations.depth.estimator import DepthAnythingV2Estimator
from surmentations.depth.provider import SharedDepthProvider
from surmentations.lens import (
    DirtSoil,
    FocusShift,
    FoliageIntrusion,
    FrostOnGlass,
    HousingOccluders,
    IrDomeGlare,
    LensTamper,
    SnowOnHousing,
    SourceGlare,
    SpiderWeb,
    SunFlare,
    WaterDroplets,
)
from surmentations.perception import (
    GroundPlaneGeometryEstimator,
    OpenVocabularyVehicleEstimator,
    SegmentationLabelEstimator,
)
from surmentations.presets.severity import GROUND_SEVERITY, SEVERITY
from surmentations.scene import CastShadows

OUT_DIR = Path(__file__).parent / "examples"
REFERENCE_IMAGE = OUT_DIR / "reference.webp"

# Output file stem -> the key that effect uses in the severity presets.
EFFECTS: dict[str, str] = {
    "water_droplets": "WaterDroplets",
    "dirt_soil": "DirtSoil",
    "sun_flare": "SunFlare",
    "fog": "RandomFog",
    "rain": "RandomRain",
    "snow": "RandomSnow",
    # Surveillance-stream effects (plan.md 6.2).
    "housing_occluders": "HousingOccluders",
    "cast_shadows": "CastShadows",
    "night_ir": "NightIrMode",
    "night_rain": "NightRain",
    "ac_flicker": "AcFlicker",
    "rolling_shutter": "RollingShutter",
    "exposure_transient": "ExposureTransient",
    "wdr_tone_mapping": "WdrToneMapping",
    "denoise_artifacts": "TemporalDenoiseArtifacts",
    "video_codec": "VideoCodecArtifacts",
    # Appended, not filed beside night_rain: every effect draws from one
    # generator in this order, so inserting an entry re-rolls the published
    # image of everything after it.
    "night_snow": "NightSnow",
    "night_droplets": "WaterDroplets",
    "sensor_noise": "SensorNoise",
    "night_fog": "NightFog",
    "source_glare": "SourceGlare",
    "transmission_faults": "TransmissionFaults",
    # The ground's own ladder, under light weather that does not change
    # along the row. See GROUND_ROWS.
    "wet_ground": "RandomRain",
    "snow_cover": "RandomSnow",
    # A web across the housing, lit by the infrared ring. Last, for the
    # reason night_snow is where it is.
    "spider_web": "SpiderWeb",
    # The second round of additions, in the order they were built.
    "night_insects": "NightInsects",
    "ir_dome_glare": "IrDomeGlare",
    "frost_on_glass": "FrostOnGlass",
    "snow_on_housing": "SnowOnHousing",
    "lens_tamper": "LensTamper",
    "foliage_intrusion": "FoliageIntrusion",
    "ir_cut_filter_fault": "IrCutFilterFault",
    "demosaic_artifacts": "DemosaicArtifacts",
    "analog_video": "AnalogVideoArtifacts",
    "focus_shift": "FocusShift",
    "camera_vibration": "CameraVibration",
    "on_screen_overlay": "OnScreenOverlay",
    "ground_fog": "GroundFog",
    "local_plumes": "LocalPlumes",
    "heat_shimmer": "HeatShimmer",
    # A branch again, as the infrared ring shows it.
    "night_foliage": "FoliageIntrusion",
    # Night in colour. With the plain provider there is nothing to say
    # where a lamp is, and the row is a night lit by the sky's glow alone;
    # the lit one is among the AWARE_ROWS.
    "night_color": "NightColorMode",
    # The third round: what a review of where detectors fail on fixed
    # cameras found missing (docs/cctv_failure_coverage.md).
    "edge_enhancement": "EdgeEnhancement",
    "mount_shift": "MountShift",
    # Drawn with the provider that reads the scene and no other: without
    # labels there is nothing to say what could have moved. See
    # READS_THE_SCENE.
    "subject_motion": "SubjectMotion",
    # A sun out of frame over a dome a cloth has been drawn across.
    "wiped_dome": "SunFlare",
    # A sub-stream on a bit budget, each cell smaller and poorer.
    "sub_stream": "VideoCodecArtifacts",
}

# Rows that climb `GROUND_SEVERITY` and hold the weather still, and the row
# each one borrows its per-variant overrides from. In the `rain` and `snow`
# rows the ground climbs with the weather, level for level, because a row has
# one axis; these two are there to show that it does not have to.
GROUND_ROWS: dict[str, str] = {"wet_ground": "rain", "snow_cover": "snow"}
GROUND_ROW_WEATHER_LEVEL = 1
# Pitch of the camera in the reference photograph, estimated by eye.
REFERENCE_PITCH_DEG = (14.0, 22.0)

# Lit by the camera's own illuminator, so shown over an infrared night
# version of the scene.
LAMP_LIT = (
    "night_rain", "night_snow", "night_droplets", "spider_web", "night_insects", "ir_dome_glare",
    "night_foliage",
)  # fmt: skip

# Needs the ffmpeg binary; skipped with a warning rather than crashing the run.
_NEEDS_FFMPEG = {"video_codec", "transmission_faults", "sub_stream"}

# Rows that have no picture without a provider that reads the scene, and are
# drawn with it under their own name and not as a twin.
READS_THE_SCENE = ("subject_motion",)

# The sub-stream row's budget in bits a pixel and its size, by cell: from a
# main stream's keyframe to a ninth of the pixels at a third of the bits
# for each. The reference is 640 pixels across, so its smallest cell is a
# stream 211 wide, with a whole scene's detail in it: starved sooner than
# a sub-stream of a real sensor's width at the same figure.
SUB_STREAM_CELLS: tuple[tuple[float, float], ...] = (
    (0.8, 1.0), (0.6, 0.75), (0.45, 0.5), (0.35, 0.4), (0.25, 0.33),
)  # fmt: skip

LEVELS = sorted(SEVERITY)

# Entrance pupil for each water-droplet variant, in millimetres. How sharp
# water on the glass looks is set by the aperture and by nothing else, so the
# row alternates a stopped-down iris with an open one: the same kind of wet
# pane, crisp in one cell and dissolved into soft patches in the next. Fixed
# by position rather than drawn, so adding it re-rolled no other image.
DROPLET_APERTURES_MM: tuple[float, ...] = (0.6, 2.4, 0.9, 2.8, 0.5)

# Deposit mixes that correspond to recognisable environments, so the dirt row
# shows the palette's actual range instead of five draws from the same bag.
DEPOSIT_MIXES: tuple[tuple[str, ...], ...] = (
    ("limescale",),                           # dried sea spray, hard water
    ("mineral_dust", "limescale"),            # dry dusty road
    ("soot", "road_film"),                    # urban traffic
    ("clay_soil", "mineral_dust"),            # unsealed track
    ("pollen", "mineral_dust", "road_film"),  # spring, everything at once
)


def _base_scene(max_dim: int = 640) -> np.ndarray:
    """Real reference photo (docs/examples/reference.webp), downscaled and in RGB.

    A real highway/traffic scene with genuine depth structure (near road ->
    mid-ground cars/guardrail -> distant buildings/skyline), which is what the
    depth-conditioned effects (fog/rain/snow) actually need to look
    convincing, unlike a flat synthetic scene.
    """
    img_bgr = cv2.imread(str(REFERENCE_IMAGE))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read reference image at {REFERENCE_IMAGE}")
    height, width = img_bgr.shape[:2]
    scale = max_dim / max(height, width)
    img_bgr = cv2.resize(img_bgr, (int(width * scale), int(height * scale)))
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _span(
    rng: np.random.Generator, low: float, high: float, width: float = 0.35
) -> tuple[float, float]:
    """A random sub-interval of ``[low, high]``, not a single value.

    Overrides here have to stay *ranges*. Collapsing one to a scalar would make
    the transform deterministic in that quantity for the whole variant, which
    is exactly the failure the transforms were fixed to avoid — a docs gallery
    is no reason to reintroduce it.
    """
    span = (high - low) * width
    centre = float(rng.uniform(low + span / 2.0, high - span / 2.0))
    return (centre - span / 2.0, centre + span / 2.0)


# How far a jittered band may exceed the preset band it came from. Without a
# ceiling the shift and stretch compound: severity 5's rain band nominally
# tops out at 100 mm/h but was drawing up to 137, and levels 3-5 overlapped so
# heavily the ladder stopped ordering anything.
_JITTER_HEADROOM = 1.1


def _jitter_band(
    band: tuple[float, float], rng: np.random.Generator, floor: float = 0.0
) -> tuple[float, float]:
    """Shift and stretch a ``(min, max)`` band, keeping it a band.

    Used to vary a quantity the severity preset already sets, without
    discarding what severity chose: the level still decides roughly how bad
    the weather is, and this moves the window around that.

    Clamped at **both** ends. The floor is the transform's own validated
    minimum; the ceiling keeps the jittered band from wandering out of the
    severity level it belongs to, which is what makes the ladder mean
    something.
    """
    low, high = band
    shift = float(rng.uniform(0.75, 1.4))
    stretch = float(rng.uniform(0.9, 1.6))
    centre = 0.5 * (low + high) * shift
    half = 0.5 * (high - low) * stretch

    ceiling = high * _JITTER_HEADROOM
    jittered_low = min(max(floor, centre - half), ceiling)
    jittered_high = min(max(jittered_low + 1e-3, centre + half), ceiling)
    return (jittered_low, jittered_high)


def _variant_kwargs(
    name: str, index: int, rng: np.random.Generator, preset: dict[str, Any]
) -> dict[str, Any]:
    """Per-variant overrides for the knobs severity intentionally excludes.

    ``index`` runs alongside the severity level, so a variant differs in both
    how bad the weather is and how the shot is set up. ``preset`` is the
    severity entry, so an override can *move* a value severity already set
    rather than replacing it outright.
    """
    if name == "water_droplets":
        return {
            # How much glass the frame spans fixes a drop's size in
            # millimetres, and so whether it beats contact-line pinning and
            # runs. A wide pane puts several runners on the glass; a narrow one
            # leaves every drop pinned as a round bead.
            "pane_width_range_mm": _span(rng, 25.0, 260.0),
            "contact_angle_hysteresis_range": _span(rng, 0.15, 0.7),
            "aperture_diameter_range_mm": (DROPLET_APERTURES_MM[index],) * 2,
        }
    if name == "night_droplets":
        return {
            # The camera's own ring lights the water, and the iris is open.
            "illuminator_glow_range": (0.7, 1.4),
            "aperture_diameter_range_mm": (1.4, 3.0),
            "pane_width_range_mm": _span(rng, 40.0, 200.0),
        }
    if name == "dirt_soil":
        return {"deposits": DEPOSIT_MIXES[index % len(DEPOSIT_MIXES)]}
    if name == "sun_flare":
        return {
            # Every ghost sits on the source-to-centre line, so moving the
            # source relocates the whole chain — and changes the angle of
            # incidence at the internal surfaces, which blue-shifts the
            # coatings' notch and retints the ghosts.
            "flare_position": (
                float(rng.uniform(0.05, 0.95)),
                float(rng.uniform(0.02, 0.35)),
            ),
            "aperture_blades_range": (int(rng.integers(5, 8)), int(rng.integers(8, 10))),
            "streak_probability": 1.0,
            "coating_wavelength_range": (
                float(rng.uniform(440.0, 500.0)),
                float(rng.uniform(560.0, 640.0)),
            ),
        }
    if name == "fog":
        # How far the scene is assumed to extend, which scales the whole
        # optical depth.
        return {"depth_scale": float(rng.uniform(40.0, 90.0))}
    if name == "rain":
        return {
            # Camera pitch is what makes streaks splay: parallel world lines
            # project through a vanishing point, which a level camera puts at
            # infinity and a tilted one brings into view.
            "camera_pitch_range_deg": _span(rng, 0.0, 28.0),
            "wind_angle_range": (
                float(rng.uniform(-22.0, -2.0)),
                float(rng.uniform(2.0, 22.0)),
            ),
            # Move the severity's rain-rate window rather than replacing it,
            # so the ladder still orders the rows while no two samples share a
            # rate. Clamped to the transform's own validated floor.
            "rain_rate_range_mm_h": _jitter_band(
                preset["rain_rate_range_mm_h"], rng, floor=MIN_RAIN_RATE_MM_H
            ),
            # Severity does not touch the drop-size window, but it changes the
            # picture: raising the lower bound drops the fine drizzle texture
            # and leaves only the bold streaks, while the upper bound sets how
            # heavy the heaviest drops get.
            "drop_diameter_range_mm": (
                float(rng.uniform(0.6, 1.2)),
                float(rng.uniform(3.5, 6.0)),
            ),
        }
    if name == "night_ir":
        return {
            # How far the illuminator reaches is the dominant variable in a
            # night scene: it decides where the usable band of distance sits.
            "illuminator_range_m": _span(rng, 3.0, 20.0),
            "beam_falloff_range": _span(rng, 0.5, 5.0),
        }
    if name == "heat_shimmer":
        # A long lens over a long path, which is the only place shimmer is:
        # across this photograph's own few hundred metres through a wide
        # lens it rightly does nothing.
        return {"depth_scale": 6000.0, "horizontal_fov_range_deg": (3.0, 5.0)}
    if name == "ground_fog":
        # Seen as this photograph was taken, from a bridge and over some
        # hundreds of metres: it is along the distance that a layer on the
        # ground shows, and against the provider's stand-in of a few tens
        # of metres there is none.
        return {
            "depth_scale": float(rng.uniform(250.0, 450.0)),
            "camera_pitch_range_deg": REFERENCE_PITCH_DEG,
            "camera_height_range_m": (6.0, 9.0),
        }
    if name == "night_foliage":
        # The same branch under the infrared ring: no daylight for the
        # leaves to be green in, and the lamp's light by their distance.
        return {
            "leaf_light_range": (0.0, 0.0),
            "illuminator_gain_range": _span(rng, 2.0, 5.0),
            "exposure_time_range": (0.02, 0.04),
        }
    if name == "local_plumes":
        # Nearer this photograph's own distances. Against the provider's
        # stand-in of a few tens of metres the road in the foreground is
        # three metres away, and a vent a metre wide fills the frame.
        return {"depth_scale": 100.0}
    if name == "focus_shift":
        # An open lens: the stop is what the blur is the image of.
        return {"aperture_diameter_range_mm": _span(rng, 1.8, 2.8)}
    if name == "lens_tamper":
        # One kind a cell, in turn.
        return {"kinds": (("spray", "tape", "cover")[index % 3],)}
    if name == "housing_occluders":
        # Day (silhouettes) or night under the IR ring (glowing).
        return {"glow_range": (0.0, 0.0) if index % 2 == 0 else _span(rng, 0.8, 2.0)}
    if name == "cast_shadows":
        return {"camera_pitch_deg": float(rng.uniform(2.0, 20.0))}
    if name == "ac_flicker":
        # 50 Hz and 60 Hz mains give different band counts for the same
        # readout, so alternate rather than picking one.
        #
        # Readout time is deliberately *not* overridden here. It used to be,
        # with a hardcoded (0.008, 0.033) s copied from an older library
        # default, and when that default was widened to (0.020, 0.060) to get
        # a legible band count the override silently kept the gallery on the
        # old fast range — so the fix never reached a single rendered frame.
        # An override that duplicates a range the transform already owns is a
        # copy waiting to go stale; vary what this variant is actually about
        # and let the library's own range stand.
        return {"mains_frequency_hz": 50.0 if index % 2 == 0 else 60.0}
    if name == "video_codec":
        return {"codec": "h264" if index % 2 == 0 else "h265"}
    if name == "sub_stream":
        budget, scale = SUB_STREAM_CELLS[index % len(SUB_STREAM_CELLS)]
        return {
            "bits_per_pixel_range": (budget, budget),
            "substream_scale_range": (scale, scale),
            "stale_block_probability": 0.0,
        }
    if name == "wiped_dome":
        # The fan and the dust, and little else: a sun the frame does not
        # show, so no glare round it, and no ghosts or scratches drawn over
        # the rays.
        return {
            "wipe_fan_probability": 1.0,
            "dust_scatter_probability": 1.0,
            "off_frame_probability": 1.0,
            # Just past the edge, and strokes that differ widely: a fan
            # across most of the frame.
            "off_frame_reach_range": (0.03, 0.2),
            "wipe_fan_spread_range_deg": (22.0, 40.0),
            "ghost_count_range": (0, 2),
            "scratch_count_range": (0, 0),
            "dispersion_ring_probability": 0.0,
            "streak_probability": 0.0,
        }
    if name == "subject_motion":
        # Everything that can move, moving, seen as the photograph was taken.
        return {"moving_share_range": (1.0, 1.0), "camera_pitch_range_deg": REFERENCE_PITCH_DEG}
    if name == "snow":
        return {
            # Pitch also decides which surfaces face up, and so where snow
            # settles.
            "camera_pitch_range_deg": _span(rng, 2.0, 25.0),
            "fall_angle_range": (
                float(rng.uniform(-25.0, -5.0)),
                float(rng.uniform(5.0, 25.0)),
            ),
            "flutter_range": (
                float(rng.uniform(5.0, 15.0)),
                float(rng.uniform(20.0, 40.0)),
            ),
        }
    return {}


def _build(
    name: str,
    level: int,
    index: int,
    rng: np.random.Generator,
    provider: SharedDepthProvider,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Construct one transform at ``level`` severity with this variant's overrides.

    ``extra`` is applied last. It is how ``generate_scene_examples.py`` tells
    a transform what it cannot read off the picture: how far the camera is
    pitched, whether it is night, how bright the sky outside the frame is.
    """
    key = EFFECTS[name]
    preset: dict[str, Any] = SEVERITY[level][key]
    if name in GROUND_ROWS:
        preset = {**SEVERITY[GROUND_ROW_WEATHER_LEVEL][key], **GROUND_SEVERITY[level][key]}
    elif name in ("rain", "snow"):
        preset = {**preset, **GROUND_SEVERITY[level][key]}
    ground_row = name in GROUND_ROWS
    name = GROUND_ROWS.get(name, name)
    kwargs: dict[str, Any] = {"p": 1.0, **preset}
    kwargs.update(_variant_kwargs(name, index, rng, preset))
    if ground_row:
        # Which pixels are level ground depends on the camera's pitch, and
        # the rain and snow rows vary it over 0-28 degrees to show what it
        # does to streaks. A row about the ground is told the pitch this
        # photograph was taken at, or half its cells find half the road.
        kwargs["camera_pitch_range_deg"] = REFERENCE_PITCH_DEG
    kwargs.update(extra or {})

    if name in ("water_droplets", "night_droplets"):
        return WaterDroplets(**kwargs)
    if name == "dirt_soil":
        return DirtSoil(**kwargs)
    if name in ("sun_flare", "wiped_dome"):
        return SunFlare(**kwargs)
    if name == "fog":
        return RandomFog(depth_provider=provider, **kwargs)
    if name == "rain":
        return RandomRain(depth_provider=provider, **kwargs)
    if name == "night_rain":
        return NightRain(**kwargs)
    if name == "night_snow":
        return NightSnow(**kwargs)
    if name == "housing_occluders":
        return HousingOccluders(**kwargs)
    if name == "cast_shadows":
        return CastShadows(depth_provider=provider, **kwargs)
    if name == "night_ir":
        return NightIrMode(depth_provider=provider, **kwargs)
    if name == "ac_flicker":
        return AcFlicker(**kwargs)
    if name == "rolling_shutter":
        return RollingShutter(**kwargs)
    if name == "sensor_noise":
        return SensorNoise(**kwargs)
    if name == "night_color":
        return NightColorMode(depth_provider=provider, **kwargs)
    if name == "night_fog":
        return NightFog(depth_provider=provider, **kwargs)
    if name == "source_glare":
        return SourceGlare(**kwargs)
    if name == "exposure_transient":
        return ExposureTransient(**kwargs)
    if name == "wdr_tone_mapping":
        return WdrToneMapping(**kwargs)
    if name == "denoise_artifacts":
        return TemporalDenoiseArtifacts(**kwargs)
    if name in ("video_codec", "sub_stream"):
        return VideoCodecArtifacts(**kwargs)
    if name == "edge_enhancement":
        return EdgeEnhancement(**kwargs)
    if name == "mount_shift":
        return MountShift(**kwargs)
    if name == "subject_motion":
        return SubjectMotion(depth_provider=provider, **kwargs)
    if name == "transmission_faults":
        return TransmissionFaults(**kwargs)
    if name == "spider_web":
        return SpiderWeb(**kwargs)
    if name == "night_insects":
        return NightInsects(**kwargs)
    if name == "ir_dome_glare":
        return IrDomeGlare(**kwargs)
    if name == "frost_on_glass":
        return FrostOnGlass(**kwargs)
    if name == "snow_on_housing":
        return SnowOnHousing(**kwargs)
    if name == "lens_tamper":
        return LensTamper(**kwargs)
    if name in ("foliage_intrusion", "night_foliage"):
        return FoliageIntrusion(**kwargs)
    if name == "ir_cut_filter_fault":
        return IrCutFilterFault(**kwargs)
    if name == "demosaic_artifacts":
        return DemosaicArtifacts(**kwargs)
    if name == "analog_video":
        return AnalogVideoArtifacts(**kwargs)
    if name == "focus_shift":
        return FocusShift(**kwargs)
    if name == "camera_vibration":
        return CameraVibration(**kwargs)
    if name == "on_screen_overlay":
        return OnScreenOverlay(**kwargs)
    if name == "ground_fog":
        return GroundFog(depth_provider=provider, **kwargs)
    if name == "local_plumes":
        return LocalPlumes(depth_provider=provider, **kwargs)
    if name == "heat_shimmer":
        return HeatShimmer(depth_provider=provider, **kwargs)
    return RandomSnow(depth_provider=provider, **kwargs)



# How many draws to take per gallery cell before choosing one to show.
_GALLERY_DRAWS = 7


# Effects that are about the lights in a night scene, which the daylit
# reference photograph does not have and an infrared conversion of it does
# not give it. They are shown over a real night street from sample_scenes/
# (CC0; see SOURCES.md there).
LAMP_SCENE = Path(__file__).resolve().parents[1] / "sample_scenes" / "street_night.jpg"
NEEDS_LAMPS = ("night_fog", "source_glare")


def _lamp_scene(max_dim: int = 640) -> np.ndarray:
    """The night street the lamp-lit effects are shown over, as RGB, at most ``max_dim`` across."""
    image = cv2.imread(str(LAMP_SCENE))
    if image is None:
        raise FileNotFoundError(f"Could not read {LAMP_SCENE}")
    height, width = image.shape[:2]
    scale = max_dim / max(height, width)
    image = cv2.resize(image, (int(width * scale), int(height * scale)))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# The rows drawn a second time, as `<row>_aware_<n>.webp`, with a provider
# that reads the scene: its labels, its camera, its vehicles and its street
# lamps. They are the rows whose picture depends on that reading. Rain and
# the wet road gain the traffic's spray and lamps, which are off by default
# and cannot be drawn without it; snow gains its wheel tracks; the night
# rows are lit from the scene's own lamps, and what falls or hangs in the
# air at night shows in their light.
AWARE_ROWS = (
    "rain", "wet_ground", "snow", "snow_cover", "night_ir", "night_color", "night_rain",
    "night_snow", "night_fog",
)  # fmt: skip
ROAD_TRAFFIC: dict[str, Any] = {
    "spray_range": (0.6, 0.6),
    "vehicle_lamp_range": (1.0, 1.0),
    "traffic_speed_range_kmh": (95.0, 115.0),
}
AWARE_EXTRA: dict[str, dict[str, Any]] = {"rain": ROAD_TRAFFIC, "wet_ground": ROAD_TRAFFIC}
# How far the reference photograph reaches, by eye, for the provider that
# reads it: its camera's height is estimated, and this is what it falls
# back on.
REFERENCE_DEPTH_M = (3.0, 300.0)


def _colour_night_base(scene: np.ndarray, provider: SharedDepthProvider, level: int) -> np.ndarray:
    """The scene as a colour camera sees it at night, for fog lit by the scene's own lamps."""
    night = NightColorMode(depth_provider=provider, p=1.0, **SEVERITY[level]["NightColorMode"])
    night.set_random_seed(11)
    return night(image=scene)["image"]


def _night_base(
    scene: np.ndarray, provider: SharedDepthProvider, level: int
) -> np.ndarray:
    """The scene as an IR camera sees it, for the effects that presuppose night."""
    night = NightIrMode(depth_provider=provider, p=1.0, **SEVERITY[level]["NightIrMode"])
    night.set_random_seed(11)
    return night(image=scene)["image"]


def _snowy_night_base(
    scene: np.ndarray,
    provider: SharedDepthProvider,
    level: int,
    pitch_deg: tuple[float, float] = REFERENCE_PITCH_DEG,
) -> np.ndarray:
    """The scene with snow lying on it, as an IR camera sees it: what night snow falls over.

    ``NightSnow`` draws the flakes the lamp lights and nothing else. The snow
    on the ground is the scene's, and belongs to ``RandomSnow`` before the
    conversion to night, built with ``max_flakes=0`` so the flakes are not
    drawn twice: the order the ready-made pipelines use. The row used to be
    flakes over a bare road, which is the first minute of a snowfall at every
    level.
    """
    settled = RandomSnow(
        depth_provider=provider,
        p=1.0,
        **{
            **SEVERITY[level]["RandomSnow"],
            **GROUND_SEVERITY[level]["RandomSnow"],
            "max_flakes": 0,
            "overcast_range": (0.0, 0.0),
            "camera_pitch_range_deg": pitch_deg,
        },
    )
    settled.set_random_seed(13)
    return _night_base(settled(image=scene)["image"], provider, level)


def _render_representative(
    transform: Any, scene: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Render several draws and keep the median one, by how much it changed.

    A gallery cell is a single sample from a distribution, and showing
    whichever sample came up first misrepresents the distribution at both
    ends. Some effects can legitimately draw themselves out of existence —
    an exposure landing on a whole flicker period cancels AC banding exactly,
    which is how a camera's anti-flicker setting works, and the sun-flare
    geometry can put every artefact off frame. Those are correct outputs and
    useless illustrations: the reader cannot tell them from a bug, and three
    of the five `housing_occluders` cells were bit-identical to the input
    before this existed.

    Taking the **median** rather than the strongest draw is the point. It
    rejects the degenerate tail without reaching for the flattering tail, so
    a cell shows what that severity typically looks like. Only the seed
    varies across the draws; the preset and the per-variant jitter are fixed,
    so nothing here can make a level appear stronger than it is.
    """
    reference = scene.astype(np.float32)
    candidates = []
    for _ in range(_GALLERY_DRAWS):
        transform.set_random_seed(int(rng.integers(0, 2**31 - 1)))
        out = transform(image=scene)["image"]
        candidates.append((float(np.abs(out.astype(np.float32) - reference).mean()), out))
    candidates.sort(key=lambda pair: pair[0])
    return candidates[len(candidates) // 2][1]


def main() -> None:
    """Render the severity gallery: every effect at five levels over the reference photograph.

    Each cell is the median of several draws by how much it changed the
    frame, so that it shows a typical draw and not the strongest.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = _base_scene()
    save(OUT_DIR / "00_base_scene.webp", scene, lossless=True)

    # One provider for every depth-conditioned transform, so depth is estimated
    # once for the whole run rather than per transform — the same sharing the
    # library asks pipelines to do.
    depth_provider = SharedDepthProvider(DepthAnythingV2Estimator(**networks()))

    rng = np.random.default_rng(42)
    # Most of the time here goes into depth estimation, so show progress
    # rather than appearing to hang.
    names = [n for n in EFFECTS if n not in _NEEDS_FFMPEG or ffmpeg_path() is not None]
    if len(names) != len(EFFECTS):
        print("ffmpeg not found; skipping the video-codec examples")

    states: dict[tuple[str, int], Any] = {}
    for name in tqdm(names, total=len(names), desc="effects"):
        if name in READS_THE_SCENE:
            continue
        for index, level in enumerate(LEVELS):
            # The generator as it stood, for the row's twin to start from.
            states[name, index] = rng.bit_generator.state
            transform = _build(name, level, index, rng, depth_provider)
            # NightRain and NightSnow need their input already dark, and so
            # do water and a web lit by the infrared ring. Their
            # particles are lit by the camera rather than the sky, so on a
            # daylit frame they are as invisible as RandomRain's -- which is
            # the finding the transforms exist to answer. Showing them over a
            # sunny road would illustrate the opposite of what they do.
            lamp_lit = name in LAMP_LIT
            base = _night_base(scene, depth_provider, level) if lamp_lit else scene
            if name == "night_snow":
                base = _snowy_night_base(scene, depth_provider, level)
            if name in NEEDS_LAMPS:
                base = _lamp_scene()
            out = _render_representative(transform, base, rng)
            save(OUT_DIR / f"{name}_{index}.webp", out)

    # The same rows with a provider that reads the scene, each from the
    # generator its plain twin started from: the same variant and, as near
    # as a median of draws allows, the same draw.
    aware = SharedDepthProvider(
        DepthAnythingV2Estimator(**networks()),
        depth_range_m=REFERENCE_DEPTH_M,
        labels=SegmentationLabelEstimator(**networks()),
        geometry=GroundPlaneGeometryEstimator(),
        vehicles=OpenVocabularyVehicleEstimator(**networks()),
    )
    for name in tqdm(AWARE_ROWS, desc="with scene reading"):
        for index, level in enumerate(LEVELS):
            twin_rng = np.random.default_rng()
            twin_rng.bit_generator.state = states[name, index]
            transform = _build(name, level, index, twin_rng, aware, AWARE_EXTRA.get(name))
            base = _night_base(scene, aware, level) if name in LAMP_LIT else scene
            if name == "night_snow":
                base = _snowy_night_base(scene, aware, level)
            if name == "night_fog":
                # Over this scene made a night of, where the plain row is
                # over a night photograph: the provider knows this scene's
                # lamps, and the fog is lit by them.
                base = _colour_night_base(scene, aware, level)
            out = _render_representative(transform, base, twin_rng)
            save(OUT_DIR / f"{name}_aware_{index}.webp", out)
    # And the rows that have no other picture, each from a generator of its
    # own so that it re-rolls nothing.
    for name in READS_THE_SCENE:
        for index, level in enumerate(LEVELS):
            own_rng = np.random.default_rng([sum(name.encode()), index])
            transform = _build(name, level, index, own_rng, aware)
            out = _render_representative(transform, scene, own_rng)
            save(OUT_DIR / f"{name}_{index}.webp", out)

    print(f"Wrote {len(names)} effects x {len(LEVELS)} severities to {OUT_DIR}")
    print(f"and {len(AWARE_ROWS)} of them again with a provider that reads the scene")


if __name__ == "__main__":
    main()
