# The transforms, one page each

What each transform models, the algorithm as a diagram, every parameter, sample
output and the papers behind it. For how they fit together see
[`how_it_works.md`](../how_it_works.md); for using them, the
[README](../../README.md).

## Weather and what is in the air

| Transform | Models | Depth |
| --- | --- | --- |
| [`GroundFog`](GroundFog.md) | A shallow layer of fog over the ground, thinning with height and lying in banks. | yes |
| [`HeatShimmer`](HeatShimmer.md) | Distant detail rippled and softened by turbulent air over a long path. | yes |
| [`LocalPlumes`](LocalPlumes.md) | Plumes of steam or exhaust standing in the scene. | yes |
| [`NightFog`](NightFog.md) | Fog lit by the lamps in the frame, and optionally by the camera. | yes |
| [`NightInsects`](NightInsects.md) | Insects flying through the illuminator's beam, and dust hanging in it. | no |
| [`NightRain`](NightRain.md) | Rain streaks lit by the camera's infrared illuminator. | no |
| [`NightSnow`](NightSnow.md) | Falling snow lit by the camera's infrared illuminator. | no |
| [`RandomFog`](RandomFog.md) | Physically-grounded fog/haze, conditioned on scene depth. | yes |
| [`RandomRain`](RandomRain.md) | Physically-grounded rain: photometrically correct streaks, veil, wet ground. | yes |
| [`RandomSnow`](RandomSnow.md) | Physically-parameterised falling snow with depth-derived accumulation. | yes |

## The scene

| Transform | Models | Depth |
| --- | --- | --- |
| [`CastShadows`](CastShadows.md) | Hard-edged cast shadows on upward-facing surfaces and on what stands on them. | yes |

## Lens and housing

| Transform | Models | Depth |
| --- | --- | --- |
| [`DirtSoil`](DirtSoil.md) | Scattering dirt/grime on the lens: contrast-killing veil of scattered light. | no |
| [`FocusShift`](FocusShift.md) | A lens focused too near: by infrared, by temperature, or by a loose ring. | optional |
| [`FoliageIntrusion`](FoliageIntrusion.md) | A leafy branch hanging in front of the lens, out of focus and swaying. | no |
| [`FrostOnGlass`](FrostOnGlass.md) | A border of frost on the dome, grown in from the rim. | no |
| [`HousingOccluders`](HousingOccluders.md) | Insects and spider webs on the dome, far inside the near focus limit. | no |
| [`IrDomeGlare`](IrDomeGlare.md) | The infrared ring reflected in a dome that is dirty or badly sealed. | no |
| [`LensTamper`](LensTamper.md) | Paint sprayed on the lens, tape across it, or a cover over the housing. | no |
| [`SnowOnHousing`](SnowOnHousing.md) | A cap of snow hanging into the top of the view, and patches of it on the glass. | no |
| [`SourceGlare`](SourceGlare.md) | Flare from each compact light in the frame. | no |
| [`SpiderWeb`](SpiderWeb.md) | An orb web in front of the lens, lit by the camera's infrared illuminator. | no |
| [`SunFlare`](SunFlare.md) | Compound, physically-motivated sun/light-source lens flare. | no |
| [`WaterDroplets`](WaterDroplets.md) | Drops, runners and condensation on the glass of a far-focused camera. | no |

## Sensor, processor and link

| Transform | Models | Depth |
| --- | --- | --- |
| [`AcFlicker`](AcFlicker.md) | Horizontal banding from AC-powered lighting beating against the shutter. | no |
| [`AnalogVideoArtifacts`](AnalogVideoArtifacts.md) | A frame as it arrives over a composite or analog-HD link. | no |
| [`CameraVibration`](CameraVibration.md) | The frame displaced and smeared by a camera swinging on its mount. | no |
| [`DemosaicArtifacts`](DemosaicArtifacts.md) | False colour and zipped edges on fine detail, from a cheap camera's mosaic. | no |
| [`EdgeEnhancement`](EdgeEnhancement.md) | The halos and hardened grain of an image processor's sharpening. | no |
| [`ExposureTransient`](ExposureTransient.md) | Auto-exposure / auto-white-balance error, as a camera mid-hunt shows it. | no |
| [`IrCutFilterFault`](IrCutFilterFault.md) | A colour picture taken with the infrared-cut filter stuck open. | no |
| [`MountShift`](MountShift.md) | The camera turned about its own centre and given a longer lens, reprojected exactly. | no |
| [`NightColorMode`](NightColorMode.md) | A night in colour, lit by the scene's street lamps and its traffic. | yes |
| [`NightIrMode`](NightIrMode.md) | Monochrome IR night mode with the camera's own illuminator. | yes |
| [`OnScreenOverlay`](OnScreenOverlay.md) | A timestamp, a camera name, privacy masks and analytics zones drawn over the frame. | no |
| [`RollingShutter`](RollingShutter.md) | Shear and wobble from line-by-line readout under camera motion. | no |
| [`SensorNoise`](SensorNoise.md) | Shot and read noise on the colour filter mosaic, set by sensor gain. | no |
| [`SubjectMotion`](SubjectMotion.md) | Moving vehicles and people as a slow shutter, a noise filter and a WDR sensor show them. | yes |
| [`TemporalDenoiseArtifacts`](TemporalDenoiseArtifacts.md) | The "watercolour" flattening and chroma blotching left by 3D-NR. | no |
| [`TransmissionFaults`](TransmissionFaults.md) | Packet loss on an H.264 stream, decoded for real. | no |
| [`VideoCodecArtifacts`](VideoCodecArtifacts.md) | H.264/H.265 compression at a target quality, encoded for real. | no |
| [`WdrToneMapping`](WdrToneMapping.md) | Local tone mapping with the halos a cheap edge-preserving filter leaves. | no |

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py).
