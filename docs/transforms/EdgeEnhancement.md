# `EdgeEnhancement`

> The halos and hardened grain of an image processor's sharpening.

| | |
| --- | --- |
| Module | [`surmentations.camera.sharpening`](../../src/surmentations/camera/sharpening.py) |
| Stage | processor: sharpening |
| Needs depth | no |
| Annotations | untouched: the image only |
| Tests | [`tests/unit/test_sharpening.py`](../../tests/unit/test_sharpening.py) |

## Algorithm

```mermaid
flowchart TD
    IMG["frame, gamma-encoded"] --> LUMA["luma"]
    LUMA --> BLUR["blurred: the radius"]
    LUMA --> DETAIL["detail = luma - blur"]
    BLUR --> DETAIL
    DETAIL --> CORE["coring: under the threshold, left alone"]
    CORE --> GAIN["times the gain, added back"]
    GAIN --> LIMIT["held to the neighbourhood's brightest and darkest, plus a margin"]
    LIMIT --> OUT(["the same step added to every channel"])
```

## Model

The edge enhancement of a surveillance camera's image processor, turned up.

### Physical model

A small sensor behind a cheap lens gives a soft picture, and a picture that
looks soft does not sell a camera. So every surveillance ISP sharpens, and
ships with the sharpening well up: the block is called edge enhancement, and
it is an unsharp mask on the luma channel after gamma. The picture is
blurred, the blur is taken from the picture, and what is left, the detail,
is added back multiplied by a gain:

``
Y' = Y + gain * core(Y - blur(Y))
``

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

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gain_range` | `(0.8, 3.0)` | how many times the detail is added back, drawn per call. 0 is no sharpening; cameras ship at 1 to 2 and are often set higher; at 3 and above every edge carries a plain outline. |
| `radius_range_px` | `(0.7, 2.0)` | the sigma of the blur the detail is taken from, in pixels of the frame, drawn per call. It is the halo's width: under 1 crisps the finest detail, 2 to 3 outlines whole objects. |
| `coring_range` | `(0.0, 0.02)` | the difference in luma, of full scale, under which detail is taken for noise and left alone, drawn per call. 0 amplifies everything, the noise with it; 0.02 leaves flat areas flat and low-contrast texture with them. |
| `overshoot_range` | `(0.05, 0.25)` | how far past the brightest and darkest of its neighbourhood a pixel may be pushed, of full scale, drawn per call. It is the depth a halo is allowed. |
| `p` | `0.5` | probability that the transform is applied |

## Samples

Severity 1 to 5, left to right, from the severity gallery.

`edge_enhancement`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![edge_enhancement 1](https://desmoteo.github.io/surmentations/examples/edge_enhancement_0.webp) | ![edge_enhancement 2](https://desmoteo.github.io/surmentations/examples/edge_enhancement_1.webp) | ![edge_enhancement 3](https://desmoteo.github.io/surmentations/examples/edge_enhancement_2.webp) | ![edge_enhancement 4](https://desmoteo.github.io/surmentations/examples/edge_enhancement_3.webp) | ![edge_enhancement 5](https://desmoteo.github.io/surmentations/examples/edge_enhancement_4.webp) |

## References

- Polesel, A., Ramponi, G. and Mathews, V. J. (2000). Image enhancement via adaptive unsharp masking. *IEEE Transactions on Image Processing* 9(3), 505-510. [doi:10.1109/83.826787](https://doi.org/10.1109/83.826787)
- Ramanath, R., Snyder, W. E., Yoo, Y. and Drew, M. S. (2005). Color image processing pipeline. *IEEE Signal Processing Magazine* 22(1), 34-43. [doi:10.1109/MSP.2005.1407713](https://doi.org/10.1109/MSP.2005.1407713)

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py) from the source; edit the docstring or that script, not this page. [All transforms](README.md).
