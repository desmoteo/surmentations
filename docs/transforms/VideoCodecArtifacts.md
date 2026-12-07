# `VideoCodecArtifacts`

> H.264/H.265 compression at a target quality, encoded for real.

| | |
| --- | --- |
| Module | [`surmentations.camera.codec`](../../src/surmentations/camera/codec.py) |
| Stage | link |
| Needs depth | no |
| Annotations | untouched: the image only |

## Algorithm

```mermaid
flowchart TD
    IMG["frame"] --> SUB["a sub-stream: reduced by the camera's scaler"]
    SUB --> RATE{"a bit budget?"}
    RATE -->|"no"| CRF["the rate factor drawn"]
    RATE -->|"yes"| FIT["the finest rate factor whose picture fits it: a noisy frame gets a coarser one"]
    CRF --> ENC["encoded for real: H.264 or H.265"]
    FIT --> ENC
    ENC --> DEC["decoded: deblocking, 4:2:0 chroma, rate control"]
    DEC --> STALE["optionally: stale macroblocks from an older reference"]
    STALE --> UP["enlarged to the frame's size"]
    UP --> OUT([frame])
```

## Model

Video-codec artefacts, produced by actually encoding rather than approximating.

### Why not JPEG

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

### Inter-frame damage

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

### A bit budget, and what noise does to it

A camera does not encode at a quality. It is given a bitrate, and its rate
control finds the quantiser that meets it. So what a frame looks like
depends on what is in it: a clean daylit frame meets the budget at a fine
quantiser, and the same scene at night, under the sensor's noise, does not.
Noise is detail to an encoder and the most expensive kind, since nothing
predicts it, and a frame of it costs several times a clean one at any
quality. The budget is the same, so the quantiser goes coarse and the
picture goes to blocks: the bitrate starvation of a night stream.

`bits_per_pixel_range` asks for that. The frame is encoded at the finest
quantiser whose picture fits the budget drawn, found by trying the
encoder's own output. Put after `SensorNoise` in a pipeline, it does to a
noisy frame what a camera's encoder does.

A stream's quality also moves with its frames. A keyframe is coded whole and
the frames after it as changes to it, each to its own share of the budget,
and where the two are quantised unequally the picture sharpens and softens
once a keyframe interval: keyframe pulsing. A single frame is one moment of
that, and drawing the quantiser or the budget per frame from a range is how
a set of frames comes to hold all of them.

### The sub-stream

Most cameras send two streams: the main one at the sensor's resolution, for
recording, and a sub-stream at a quarter or a ninth of the pixels, for the
live wall and very often for the analytics. `substream_scale_range` makes
the frame one: reduced by the camera's scaler before it is encoded, and
enlarged again after, as whatever displays or analyses it does. A target a
dozen pixels tall in the main stream is four in the sub-stream before the
codec has touched it.

### Cost

Two ffmpeg subprocesses per call, 150 ms or so, nearly all of it starting
them. That is expensive next to the array operations elsewhere in this
library, so keep `p` low rather than paying it on every sample, or install
PyAV (`pip install surmentations[codec]`): the frame is then encoded in
this process, in 10 ms for H.264 at 512 pixels, and for H.264 it is the same
frame to the byte. See `_inprocess`.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `codec` | `'h264'` | `"h264"` or `"h265"`. H.265 holds detail better at the same bitrate but its artefacts are smoother and larger-scale, so the two do not look alike at matched quality. |
| `crf_range` | `(26, 40)` | constant-rate-factor range. Lower is better quality; 23 is the x264 default, and surveillance streams commonly run 28-38. |
| `stale_block_probability` | `0.25` | chance of simulating a lost reference frame. |
| `stale_block_fraction_range` | `(0.03, 0.25)` | fraction of the frame left stale when that happens. |
| `stale_crf_delta_range` | `(8, 18)` | how much worse the stale regions are, in CRF points. |
| `bits_per_pixel_range` | `None` | the stream's budget for this frame, in bits per pixel of the frame as encoded, drawn per call on a log scale; `None` (the default) for none, and the quality drawn from `crf_range`. With a budget, the frame is encoded at the finest quantiser that fits it, as a camera's rate control does, so what is in the frame decides how it looks: a noisy frame costs several times a clean one and comes out that much coarser. A 1080p stream at 2 to 4 Mbit/s and 25 frames a second has 0.04 to 0.08 bits a pixel for an average frame and several times that for a keyframe; 0.1 to 0.6 is a keyframe of such a stream, and under 0.1 a starved one. It costs four or five more encodes. |
| `substream_scale_range` | `(1.0, 1.0)` | the size of the stream encoded, as a fraction of the frame's, drawn per call: 1 for the main stream, 0.5 or 0.33 for a sub-stream of a quarter or a ninth of the pixels. The frame is reduced before it is encoded and enlarged to its own size after. |
| `substream_probability` | `1.0` | chance the frame is from the sub-stream and that range is drawn from; otherwise it is the main stream's, at its own size. For a set of frames from cameras some of which are read by their sub-stream. |
| `p` | `0.5` | probability that the transform is applied |

## Samples

Severity 1 to 5, left to right, from the severity gallery.

`video_codec`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![video_codec 1](https://desmoteo.github.io/surmentations/examples/video_codec_0.webp) | ![video_codec 2](https://desmoteo.github.io/surmentations/examples/video_codec_1.webp) | ![video_codec 3](https://desmoteo.github.io/surmentations/examples/video_codec_2.webp) | ![video_codec 4](https://desmoteo.github.io/surmentations/examples/video_codec_3.webp) | ![video_codec 5](https://desmoteo.github.io/surmentations/examples/video_codec_4.webp) |

`sub_stream`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![sub_stream 1](https://desmoteo.github.io/surmentations/examples/sub_stream_0.webp) | ![sub_stream 2](https://desmoteo.github.io/surmentations/examples/sub_stream_1.webp) | ![sub_stream 3](https://desmoteo.github.io/surmentations/examples/sub_stream_2.webp) | ![sub_stream 4](https://desmoteo.github.io/surmentations/examples/sub_stream_3.webp) | ![sub_stream 5](https://desmoteo.github.io/surmentations/examples/sub_stream_4.webp) |

## References

- Wiegand, T., Sullivan, G. J., Bjøntegaard, G. and Luthra, A. (2003). Overview of the H.264/AVC video coding standard. *IEEE Transactions on Circuits and Systems for Video Technology* 13(7), 560-576. [doi:10.1109/TCSVT.2003.815165](https://doi.org/10.1109/TCSVT.2003.815165)
- Sullivan, G. J., Ohm, J.-R., Han, W.-J. and Wiegand, T. (2012). Overview of the High Efficiency Video Coding (HEVC) standard. *IEEE Transactions on Circuits and Systems for Video Technology* 22(12), 1649-1668. [doi:10.1109/TCSVT.2012.2221191](https://doi.org/10.1109/TCSVT.2012.2221191)
- List, P., Joch, A., Lainema, J., Bjøntegaard, G. and Karczewicz, M. (2003). Adaptive deblocking filter. *IEEE Transactions on Circuits and Systems for Video Technology* 13(7), 614-619. [doi:10.1109/TCSVT.2003.815175](https://doi.org/10.1109/TCSVT.2003.815175)
- Axis Communications. Bitrate control for IP video (white paper): constant, maximum and variable bitrate, and what each costs in quality when the scene gets noisy. [link](https://whitepapers.axis.com/en/bitrate-control-for-ip-video)

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py) from the source; edit the docstring or that script, not this page. [All transforms](README.md).
