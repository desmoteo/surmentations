"""Sensor, ISP and transmission effects — the camera rather than the weather.

These sit downstream of the optical effects in ``lens/`` and the atmospheric
ones in ``atmosphere/``: the physical chain is scene -> atmosphere -> optics
-> sensor -> ISP -> codec, and applying them out of that order produces
images that could not exist (codec blocking underneath lens blur, say).

By stage: the mounting (``MountShift``, the camera re-aimed, before
anything else); the sensor (``NightIrMode`` and its filter stuck open,
``IrCutFilterFault``; ``NightColorMode``, the same night in colour;
``AcFlicker``, ``RollingShutter``, ``CameraVibration``, ``SubjectMotion``,
``SensorNoise``, ``DemosaicArtifacts``); the processor
(``ExposureTransient``, ``WdrToneMapping``, ``TemporalDenoiseArtifacts``,
``EdgeEnhancement``); the link (``VideoCodecArtifacts`` or ``AnalogVideoArtifacts``, then
``TransmissionFaults``); and ``OnScreenOverlay``, drawn by the camera
before the link or by the recorder after it.
"""

from surmentations.camera.analog import AnalogVideoArtifacts
from surmentations.camera.codec import VideoCodecArtifacts
from surmentations.camera.demosaic import DemosaicArtifacts
from surmentations.camera.denoise import TemporalDenoiseArtifacts
from surmentations.camera.exposure import ExposureTransient
from surmentations.camera.flicker import AcFlicker
from surmentations.camera.ir_cut import IrCutFilterFault
from surmentations.camera.motion import SubjectMotion
from surmentations.camera.mount import MountShift
from surmentations.camera.night_color import NightColorMode
from surmentations.camera.night_ir import NightIrMode
from surmentations.camera.overlay import OnScreenOverlay
from surmentations.camera.rolling_shutter import RollingShutter
from surmentations.camera.sensor_noise import SensorNoise
from surmentations.camera.sharpening import EdgeEnhancement
from surmentations.camera.tone_mapping import WdrToneMapping
from surmentations.camera.transmission import TransmissionFaults
from surmentations.camera.vibration import CameraVibration

__all__ = [
    "AcFlicker",
    "AnalogVideoArtifacts",
    "CameraVibration",
    "DemosaicArtifacts",
    "EdgeEnhancement",
    "ExposureTransient",
    "IrCutFilterFault",
    "MountShift",
    "NightColorMode",
    "NightIrMode",
    "OnScreenOverlay",
    "RollingShutter",
    "SensorNoise",
    "SubjectMotion",
    "TemporalDenoiseArtifacts",
    "TransmissionFaults",
    "VideoCodecArtifacts",
    "WdrToneMapping",
]
