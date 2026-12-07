# `SubjectMotion`

> Moving vehicles and people as a slow shutter, a noise filter and a WDR sensor show them.

| | |
| --- | --- |
| Module | [`surmentations.camera.motion`](../../src/surmentations/camera/motion.py) |
| Stage | sensor |
| Needs depth | yes |
| Annotations | untouched: the image only |
| Tests | [`tests/unit/test_motion.py`](../../tests/unit/test_motion.py) |

## Algorithm

```mermaid
flowchart TD
    LAB["labels: vehicle, person"] --> MOV["movers: one a piece, or a vehicle the reader found"]
    MOV --> DRAWN["drawn: which move and how fast"]
    MOV --> COURSE["read: a vehicle's course, along its road or its own length, the way its lamps say"]
    DEPTH["distance, field of view, pitch"] --> VEL["velocity across the picture: f (V Z - X Vz) / Z^2"]
    DRAWN --> VEL
    COURSE --> VEL
    MOV --> LAYERS["mover lifted off; what was behind it filled in from round it"]
    LAYERS --> LEAN["rolling shutter: the mover leant by its travel in its own rows"]
    VEL --> EXP["shutter: the mover along its path, evenly"]
    LEAN --> EXP
    EXP --> WDR["WDR pair: a long capture, then a short one half their sum later; the long one up to where it clips, channel by channel"]
    WDR --> NR["noise filter: run over the frames before, averaging only where little changed"]
    NR --> FRONT["what stands nearer than the mover put back in front"]
    FRONT --> GRAIN["the frame's grain put back where the smear took it"]
    GRAIN --> OUT(["frame, in linear light"])
```

## Model

What a camera does to the things that were moving: a slow shutter's
smear, a noise filter's trail, a two-exposure picture's double.

### Physical model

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
`RollingShutter` is the same
thing for the whole frame, when it is the camera that moves.

**The temporal noise filter.** 3D-NR averages each frame into the last:
`out = frame + w * a * (previous_out - frame)`, with `w` the nearer 1
the darker the scene. A still background loses its noise. A mover would
leave an echo at each place it was, each weaker than the one before by
`w`, and to prevent that the filter watches for motion: `a` falls to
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
short one `ratio` times shorter, the short starting as the long is read,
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

### What is not in the photograph, and where it comes from

**Which things are movers** is read: the pixels the scene's labels call
vehicle or person (`labels`), one mover to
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
  the direction it is longest in (`road_course`). A junction or a
  square, as long one way as another, has no line.
* **Along its own length** otherwise. The shape of its box says how far
  that lies off the line of sight: a car end-on is a box as wide as a car
  is wide, side-on as wide as it is long, and from above taller by as much
  of its roof as the camera looks down on (`viewing_angle`); the lean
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
`LabelLegibility`.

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

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `depth_provider` | required | one shared provider, with labels. |
| `moving_share_range` | `(0.4, 1.0)` | the share of the frame's vehicles and people that are moving, drawn per call. The rest are parked or standing, and untouched. |
| `vehicle_speed_range_mps` | `(3.0, 17.0)` | a moving vehicle's speed, in metres a second, drawn for each. 14 is 50 km/h. |
| `pedestrian_speed_range_mps` | `(0.7, 2.2)` | a moving person's. |
| `exposure_time_range_s` | `(0.01, 0.08333333333333333)` | how long the shutter is open, drawn per call on a log scale. A daylit frame's is under a hundredth of a second and smears nothing; a night camera's slow shutter is a twenty-fifth to a twelfth. |
| `trail_probability` | `0.35` | chance the frame has been through a temporal noise filter, which leaves each mover's echoes behind it. |
| `trail_weight_range` | `(0.4, 0.85)` | with one, the share of each output frame that is the output before it where nothing moved, drawn per call: 0.5 remembers two or three frames, 0.85 a dozen. |
| `trail_threshold_range` | `(0.06, 0.25)` | the difference in brightness the filter takes for motion and stops averaging across, as a difference of square roots of linear luminance (near enough, of code values over 255), drawn per call. A mover that differs from what is behind it by less than this trails; one that differs by twice it does not. Cameras raise it with the gain, so a night picture's is several times a day picture's. |
| `frame_rate_range_hz` | `(12.0, 30.0)` | the stream's frame rate, drawn per call: the frames the filter remembers are one frame's travel apart. |
| `wdr_probability` | `0.25` | chance the frame is a two-exposure WDR picture of the staggered kind, which shows a mover where each capture found it. |
| `wdr_exposure_ratio_range` | `(4.0, 32.0)` | with one, how many times longer the long exposure is than the short, drawn per call on a log scale. The long one is the exposure drawn above, the two are half their sum apart, and the long capture clips sooner the higher the ratio: 4 for a little more range, 16 to 32 for a doorway against the sun. |
| `readout_time_range_s` | `(0.005, 0.033)` | how long the rolling shutter takes to read the frame, drawn per call. A mover leans by its travel in the share of that its own rows take. |
| `horizontal_fov_range_deg` | `(60.0, 100.0)` | field of view, drawn per call. Where the scene's is known it is used in its place. |
| `camera_pitch_range_deg` | `(5.0, 35.0)` | how far the camera looks down, likewise. |
| `p` | `0.5` | probability that the transform is applied |

## Samples

Severity 1 to 5, left to right, from the severity gallery.

`subject_motion`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![subject_motion 1](https://desmoteo.github.io/surmentations/examples/subject_motion_0.webp) | ![subject_motion 2](https://desmoteo.github.io/surmentations/examples/subject_motion_1.webp) | ![subject_motion 3](https://desmoteo.github.io/surmentations/examples/subject_motion_2.webp) | ![subject_motion 4](https://desmoteo.github.io/surmentations/examples/subject_motion_3.webp) | ![subject_motion 5](https://desmoteo.github.io/surmentations/examples/subject_motion_4.webp) |

## References

- Jia, J. (2007). Single image motion deblurring using transparency. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. [doi:10.1109/CVPR.2007.383029](https://doi.org/10.1109/CVPR.2007.383029)
- Ben-Ezra, M. and Nayar, S. K. (2004). Motion-based motion deblurring. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 26(6), 689-698. [doi:10.1109/TPAMI.2004.1](https://doi.org/10.1109/TPAMI.2004.1)
- Liang, C.-K., Chang, L.-W. and Chen, H. H. (2008). Analysis and compensation of rolling shutter effect. *IEEE Transactions on Image Processing* 17(8), 1323-1330. [doi:10.1109/TIP.2008.925384](https://doi.org/10.1109/TIP.2008.925384)
- Dubois, E. and Sabri, S. (1984). Noise reduction in image sequences using motion-compensated temporal filtering. *IEEE Transactions on Communications* 32(7), 826-831. [doi:10.1109/TCOM.1984.1096143](https://doi.org/10.1109/TCOM.1984.1096143)
- Brailean, J. C., Kleihorst, R. P., Efstratiadis, S., Katsaggelos, A. K. and Lagendijk, R. L. (1995). Noise reduction filters for dynamic image sequences: a review. *Proceedings of the IEEE* 83(9), 1272-1292. [doi:10.1109/5.406412](https://doi.org/10.1109/5.406412)
- Solhusvik, J., Kuang, J., Lin, Z., Manabe, S., Lyu, J.-H. and Rhodes, H. (2013). A comparison of high dynamic range CIS technologies for automotive applications. *International Image Sensor Workshop*. [link](https://www.imagesensors.org/Past%20Workshops/2013%20Workshop/2013%20Papers/13-3_050-solhusvik_paper3.pdf)
- Tursun, O. T., Akyüz, A. O., Erdem, A. and Erdem, E. (2015). The state of the art in HDR deghosting: a survey and evaluation. *Computer Graphics Forum* 34(2), 683-707. [doi:10.1111/cgf.12593](https://doi.org/10.1111/cgf.12593)
- Debevec, P. E. and Malik, J. (1997). Recovering high dynamic range radiance maps from photographs. *SIGGRAPH 97*, 369-378. [doi:10.1145/258734.258884](https://doi.org/10.1145/258734.258884)
- Donoho, D. L. and Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika* 81(3), 425-455. [doi:10.1093/biomet/81.3.425](https://doi.org/10.1093/biomet/81.3.425)

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py) from the source; edit the docstring or that script, not this page. [All transforms](README.md).
