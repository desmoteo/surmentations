# Where detectors fail on fixed cameras, and what covers it

A review of why CNN detectors lose accuracy on fixed outdoor cameras
(December 2026) grouped the causes into seven. This page takes them one by
one and says which transform draws each, with the parameter that carries it
where that is not the whole transform. It was written as an audit: every
cause was looked for in the code, and what was missing was built. What is
still not covered is listed at the end with the reason.

Six things came of the audit:

| Added | Where | What it covers |
| --- | --- | --- |
| The fan of coloured rays a wiped dome throws, and the dust on it lit by the sun | [`SunFlare`](transforms/SunFlare.md), `wipe_fan_*`, `dust_scatter_*` | Sun flare on dirty glass, as footage shows it |
| A bit budget, and the sub-stream | [`VideoCodecArtifacts`](transforms/VideoCodecArtifacts.md), `bits_per_pixel_range`, `substream_scale_range` | Bitrate starvation at night; low-resolution sub-streams |
| Analytics zones | [`OnScreenOverlay`](transforms/OnScreenOverlay.md), `analytics_zone_*` | Overlays that lie across the scene and not in its corners |
| [`EdgeEnhancement`](transforms/EdgeEnhancement.md) | new | Sharpening halos |
| [`SubjectMotion`](transforms/SubjectMotion.md) | new | Long-exposure motion blur, temporal-denoise trails, WDR ghosting |
| [`MountShift`](transforms/MountShift.md) | new | A changed mounting angle or field of view |

Each was built from the literature on it, cited on its page. The
ready-made pipelines draw all of them but the last, which they take as an
argument and leave at zero: where each sits, how often and why is in
[`pipelines.md`](pipelines.md#the-cameras-timing-its-sharpening-and-its-stream).

## 1. Low light and night

| Cause | Covered by | How |
| --- | --- | --- |
| The dark itself, in infrared | [`NightIrMode`](transforms/NightIrMode.md) | Monochrome by infrared reflectance, lit by the camera's own lamp as `1/z^2`, exposed and gained up as a camera does |
| The dark itself, in colour | [`NightColorMode`](transforms/NightColorMode.md) | Lit by the scene's street lamps and traffic, where a provider knows of them |
| Glare from head- and tail-lamps hiding the vehicle | `NightIrMode` and `NightColorMode`, `vehicle_lamp_range`; [`SourceGlare`](transforms/SourceGlare.md); [`NightFog`](transforms/NightFog.md) | The lamps are lit, far over full scale, where a vehicle reader found them; each compact light then flares, with a veil and a starburst; in fog each has its glow |
| High-gain noise | [`SensorNoise`](transforms/SensorNoise.md), `gain_range_db`; the night modes' own | Shot and read noise in electrons on the mosaic, so the grain is coarse and coloured |
| What the noise filter does about it | [`TemporalDenoiseArtifacts`](transforms/TemporalDenoiseArtifacts.md); [`SubjectMotion`](transforms/SubjectMotion.md), `trail_*` | Texture flattened and chroma blotched; a trail behind what moved |
| Long-exposure motion blur | [`SubjectMotion`](transforms/SubjectMotion.md), `exposure_time_range_s`; [`CameraVibration`](transforms/CameraVibration.md) | What moved, smeared along its path by its speed over its distance, its shadow with it: a vehicle along its road, the way its lamps say, behind whatever stands in front of it, with the frame's grain kept; the whole frame, by the camera's own swing |
| Monochrome IR mode | `NightIrMode` | Foliage bright and asphalt dark, which a luminance conversion gets backwards |
| IR hot-spots | `NightIrMode`, `illuminator_range_m`, `beam_falloff_range`, `retroreflector_range`; [`IrDomeGlare`](transforms/IrDomeGlare.md) | A near subject blown out against a dark background; plates and signs sending the lamp straight back; the ring of LEDs mirrored in the dome |
| Insects and spider webs lit by the IR LEDs | [`NightInsects`](transforms/NightInsects.md); [`SpiderWeb`](transforms/SpiderWeb.md); [`HousingOccluders`](transforms/HousingOccluders.md), `glow_range` | Streaks through the beam; a web in the aperture's blur; what sits on the dome, glowing |
| Rain and snow at night | [`NightRain`](transforms/NightRain.md); [`NightSnow`](transforms/NightSnow.md) | Lit by the camera's lamp, or by the lamps the night placed |

## 2. Weather and lens contamination

| Cause | Covered by | How |
| --- | --- | --- |
| Haze, fog | [`RandomFog`](transforms/RandomFog.md); [`GroundFog`](transforms/GroundFog.md); `NightFog` | By depth, per channel; as a layer on the ground; lit by lamps |
| Rain, snow | [`RandomRain`](transforms/RandomRain.md); [`RandomSnow`](transforms/RandomSnow.md) | A volume of drops or flakes with its own veil, at a rate in mm/h |
| Conditions combined, haze with rain | The pipelines, [`pipelines.md`](pipelines.md) | Weather, glass, sensor and link drawn together in the order of the imaging chain, each seeded apart |
| Droplets on the glass | [`WaterDroplets`](transforms/WaterDroplets.md) | Each drop a lens out of focus; by night with `illuminator_glow_range` |
| Dust | [`DirtSoil`](transforms/DirtSoil.md), `dust_film_range`, `deposits` | A scattering layer lit by the whole hemisphere in front of the glass |
| Condensation inside a dome | `WaterDroplets`, `condensation_*` | A milky, blurring film with an uneven edge |
| Ice | [`FrostOnGlass`](transforms/FrostOnGlass.md); [`SnowOnHousing`](transforms/SnowOnHousing.md) | Ferns grown in from the rim; a cap hanging into the view |
| Sun flare on dirty glass | [`SunFlare`](transforms/SunFlare.md), `scratch_*`, `wipe_fan_*`, `dust_scatter_*`; `DirtSoil`, `ambient_light_range`; `SourceGlare` | Veil, ghosts and a sun out of frame; streaks from scratches; the fan of spectra from a wiped dome, an even field patched pink and green as a sensor's filters show it; the iris's spikes on the sun's glints; the dome's dust lit by the sun, a veil brightest towards it with the coarse grains as discs; grime glowing under a bright sky; a star on each glint of chrome |
| Wet-road reflections | `RandomRain`, `wetness_probability`; [`road_surface.md`](road_surface.md) | A mirror by Fresnel's law on what the labels say is paving, with spray and lamps |
| Hard shadows | [`CastShadows`](transforms/CastShadows.md) | Hard-edged, on what faces up and on what stands in the shadow, by the sun's angle |
| Heat over a long view | [`HeatShimmer`](transforms/HeatShimmer.md) | Tilt and blur by the theory of seeing |

## 3. Small, distant and occluded targets

| Cause | Covered by | How |
| --- | --- | --- |
| Few pixels on the target, fewer after resizing | `VideoCodecArtifacts`, `substream_scale_range`; `SharedDepthProvider.resized` | The sub-stream an analytics is often given; and the whole pipeline run at the size the network sees, so that effects are drawn at that size and not shrunk after |
| Detail a small sensor never had | [`DemosaicArtifacts`](transforms/DemosaicArtifacts.md), `sensor_scale_range`; [`FocusShift`](transforms/FocusShift.md) | False colour at the pixel scale; a lens focused too near |
| Occlusion at the camera | [`FoliageIntrusion`](transforms/FoliageIntrusion.md); `HousingOccluders`; `SnowOnHousing`; [`LensTamper`](transforms/LensTamper.md); `OnScreenOverlay` privacy masks | A branch, an insect, a cap of snow, paint or tape; a mask, which drops the boxes it hides |
| Occlusion in the air | [`LocalPlumes`](transforms/LocalPlumes.md); fog | Steam and exhaust standing in the scene |
| A label that no longer shows its object | `LabelLegibility` (README, "Labels an effect leaves illegible") | Judges each box on the finished frame and ignores, drops or blanks it |

## 4. Compression and stream artefacts

| Cause | Covered by | How |
| --- | --- | --- |
| The quality cliff | `VideoCodecArtifacts`, `crf_range` up to 51 | H.264 or H.265 encoded and decoded for real |
| Bitrate starvation at night | `VideoCodecArtifacts`, `bits_per_pixel_range`, after `SensorNoise` | The finest quantiser whose picture fits the budget: noise costs bits, so a noisy frame comes out coarse |
| Keyframe pulsing | `VideoCodecArtifacts`, the quality or the budget drawn per frame, `stale_block_*`; [`TransmissionFaults`](transforms/TransmissionFaults.md), `frames_since_keyframe_range` | A frame is one moment of a stream whose quality moves; a set of frames holds all of them |
| Packet-loss smearing | `TransmissionFaults` | Packets removed from a real bitstream and what is left decoded |
| Low-resolution sub-streams | `VideoCodecArtifacts`, `substream_scale_range` | Reduced by the camera's scaler before encoding |
| On-screen overlays | `OnScreenOverlay` | Timestamp, name, privacy masks, analytics zones; before the codec or after the link |
| An analog link | [`AnalogVideoArtifacts`](transforms/AnalogVideoArtifacts.md) | Encoded onto a subcarrier and decoded |

## 5. Optics, sensor and image processor

| Cause | Covered by | How |
| --- | --- | --- |
| Tone mapping | [`WdrToneMapping`](transforms/WdrToneMapping.md) | Local, in log luminance, with the halos of a cheap filter |
| Focus drift with temperature or the day/night switch | `FocusShift` | The aperture's disc at each pixel's distance |
| Rolling shutter | [`RollingShutter`](transforms/RollingShutter.md); `SubjectMotion`, `readout_time_range_s` | The whole frame sheared by the camera's motion, annotations carried; a mover leant by its own |
| WDR ghosting | `SubjectMotion`, `wdr_*` | A staggered pair: the short capture half the sum of the two later, the long one used up to where it clips, channel by channel. Ghosts, grey where a dark thing passed over a bright ground, and colour at a coloured thing's edges |
| Temporal-denoise trails | `SubjectMotion`, `trail_*` | The recursive filter run over the frames before, averaging only where the size of the frame difference, low-passed, shows no motion |
| Sharpening halos | [`EdgeEnhancement`](transforms/EdgeEnhancement.md) | An unsharp mask on gamma-encoded luma, with coring and a limiter |
| Exposure and white-balance hunting | [`ExposureTransient`](transforms/ExposureTransient.md) | A gain in stops; an error along the blackbody locus |
| LED and mains flicker | [`AcFlicker`](transforms/AcFlicker.md), `pulse_exponent_range` | Bands by the mains frequency against the readout; a cheap LED driver's narrow pulses |
| Pole vibration | `CameraVibration`; `RollingShutter`, `wobble_*` | The frame summed over the camera's path; rows displaced as they are read |
| A filter stuck, a cheap mosaic | [`IrCutFilterFault`](transforms/IrCutFilterFault.md); `DemosaicArtifacts` | Infrared in a colour picture; zipped edges |

## 6. Viewpoint and site shift

| Cause | Covered by | How |
| --- | --- | --- |
| A changed mounting angle | [`MountShift`](transforms/MountShift.md), `pan_range_deg`, `tilt_range_deg`, `roll_range_deg` | A rotation about the camera's centre is a homography, exact from one picture; the lens lengthened as far as the turn needs to stay inside it; masks, boxes and keypoints follow |
| A changed field of view | `MountShift`, `zoom_range` | A longer lens, by the same formula |
| Scene effects under a steep or unusual mount | `InstallationGeometry` given to the provider ([`scene_understanding.md`](scene_understanding.md)) | Rain falls along the world's vertical, fog lies on the world's ground and a wet road mirrors about the true horizon, whatever the pitch |

## 7. Drift over time

| Cause | Covered by | How |
| --- | --- | --- |
| A replaced camera | The camera's own chain, drawn anew: `SensorNoise`, `DemosaicArtifacts`, `WdrToneMapping`, `EdgeEnhancement`, `VideoCodecArtifacts`, `FocusShift`, `OnScreenOverlay`, `MountShift` | Another sensor, another processor's taste, another stream, another aim |
| Lens dirt, gradually | `DirtSoil`, `WaterDroplets`, `SunFlare` at severity 1 to 5 ([README](../README.md), "Severity presets") | A ladder from a clean dome to a neglected one, scratches and wipe marks with it |
| Foliage, yearly | `FoliageIntrusion` | A branch grown into the view |
| Snow, yearly | `RandomSnow` with its cover; `SnowOnHousing`; `FrostOnGlass` | On the ground by where it settles, on the housing, on the glass |
| The sun's yearly path | `CastShadows`; `SunFlare`, `off_frame_*` | Longer shadows; a sun that reaches the lens in one season only |

## What is not covered, and why

- **A camera at another height or place.** A camera raised up its mast sees
  over what it used to see past, and that is in no single picture.
  `MountShift` turns the camera and lengthens its lens; it does not move
  it. A steep, high mount has to be in the training set as pictures taken
  from one.
- **A shorter lens, and lens distortion.** A wider view shows what was
  outside the frame. Distortion is Albumentations' (`OpticalDistortion`,
  `GridDistortion`), with annotation support.
- **How many pixels a target has to begin with.** The sub-stream and the
  reduced frame take pixels away as a camera does; the mix of target sizes
  in a dataset is its own, and scale augmentation is Albumentations'.
- **One object hiding another.** Occlusion here is at the camera or in the
  air. People behind people are in the data or they are not.
- **A pulsed LED caught dark.** `AcFlicker` bands a scene lit by flickering
  light. An LED sign or signal that a short exposure finds between pulses,
  in a scene lit by the sun, is not drawn.
- **Motion that is in the footage.** `SubjectMotion` draws a motion for
  each labelled vehicle and person, since a photograph has none: a parked
  car may be set moving. A walker's legs do not swing, a shadow thrown far
  from its vehicle stays where it was, and movers the labels miss do not
  move. A clip-level API would do better from real displacements.
- **A split-pixel WDR sensor's residue.** It exposes both captures at once
  and has no ghosts; what it has instead, crosstalk and a step in noise at
  the changeover, is not drawn.
- **The season of the scene itself.** Bare trees and dry grass in place of
  summer's ([`proposed_augmentations.md`](proposed_augmentations.md)).
- **Noticing drift and retraining for it.** That is monitoring, not
  augmentation. What the library gives it is the other half: frames of
  what the drift will look like, before it happens.
