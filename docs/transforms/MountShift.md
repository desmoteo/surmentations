# `MountShift`

> The camera turned about its own centre and given a longer lens, reprojected exactly.

| | |
| --- | --- |
| Module | [`surmentations.camera.mount`](../../src/surmentations/camera/mount.py) |
| Stage | mounting: where the camera points, before anything else |
| Needs depth | no |
| Annotations | moves masks, boxes and keypoints with the pixels |
| Tests | [`tests/unit/test_mount.py`](../../tests/unit/test_mount.py) |

## Algorithm

```mermaid
flowchart TD
    DRAW["pan, tilt, roll, zoom"] --> R["rotation R about the camera's centre"]
    FOV["field of view"] --> K["lens K: focal length in pixels"]
    R --> H["homography  K' R K^-1"]
    K --> H
    DRAW --> COVER["zoom raised until the view lies inside the picture"]
    COVER --> H
    H --> IMG["frame resampled"]
    H --> ANN["masks by nearest neighbour, keypoints moved, boxes round their four corners and clipped"]
    IMG --> OUT([frame])
    ANN --> OUT
```

## Model

The same camera aimed, levelled or lensed a little differently.

### Physical model

A detector tuned on one camera's pictures has learned that camera's view:
where the horizon lies, how steeply the road is seen, how large a person is
at each row. Then the mount slips. Wind works a bracket loose, a ladder
knocks the housing, a technician re-aims it after cleaning, or the camera is
replaced by one with another lens; and at the next site it was never the
same to begin with. Appearance is unchanged and every object is somewhere
else, at another size and another slant, which no adaptation of colour or
texture corrects.

Part of that can be had exactly from one picture, and part cannot.

**A rotation can.** A camera turned about its own optical centre sees the
same rays; they only fall elsewhere on the sensor. The new picture is the
old one moved by a homography that depends on the rotation and the lens and
on nothing in the scene, no depth and no guess:

``
x' ~ K' R K^-1 x
``

with `K` the old lens (its focal length in pixels, from the field of
view), `R` the rotation and `K'` the new lens. Tilted down, the horizon
rises and the ground's lines converge higher; panned, the view slides and
shears as it does through a real lens, not as a translation of the image
would; rolled, the horizon runs off level.

**A longer lens can** by the same formula: a focal length `zoom` times the
old magnifies about the principal point. A shorter one cannot, having to
show what was outside the frame.

**A move cannot.** A camera raised two metres up its mast sees over things
it used to see past: what each ray meets changes, and that is in no single
picture. Nothing here stands in for it. A steep, high mount has to be in
the training set as pictures taken from one.

Where the new view looks past the old frame there is nothing to show, and
a band of the frame's edge drawn out to fill it is a mark no camera makes
and a network learns in an epoch. A longer lens hides it: a `zoom` of 1.1
covers a slip of about three degrees at an 80 degree field of view. So the
lens is made as much longer than the one drawn as the slip needs for the
new view to lie inside the old (`covering_zoom`), and no longer: a
camera knocked six degrees comes out looking six degrees aside through a
lens a fifth longer, which is the nearest view to its own that the picture
holds. `keep_inside=False` keeps the lens as drawn and repeats the
frame's edge where the view leaves it, as `RollingShutter` does.

Masks are moved as the image is, by nearest neighbour; keypoints by the
same homography; a box becomes the box round where its four corners land,
clipped to the frame, and is dropped if it left the frame altogether.

A geometry given for the camera (`geometry`)
describes it before the shift: put this transform first in a pipeline, and
give the provider no fixed pitch if the pitch is what this draws.

Conventions as in the geometry module: tilt is positive when the camera
looks further down, pan when it turns to the right, roll when the horizon
runs downhill to the right in the picture.

Reference: Hartley, R., Zisserman, A. (2004). Multiple View Geometry in
Computer Vision, 2nd ed., section 8.4: a camera rotating about its centre.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `pan_range_deg` | `(-4.0, 4.0)` | how far the camera is turned to the right (negative, to the left), in degrees, drawn per call. |
| `tilt_range_deg` | `(-4.0, 4.0)` | how far it is tilted further down (negative, up). |
| `roll_range_deg` | `(-3.0, 3.0)` | how far it is rolled: positive runs the horizon downhill to the right. |
| `zoom_range` | `(1.0, 1.2)` | the new focal length as a multiple of the old, 1 or more, drawn per call. A longer lens also hides the edge a rotation uncovers. |
| `horizontal_fov_range_deg` | `(60.0, 100.0)` | the camera's field of view before the shift, drawn per call. Where the scene's is known it is used in its place. |
| `keep_inside` | `True` | make the lens as much longer than the one drawn as the turn needs for the view to stay inside the picture. `False` keeps it as drawn and repeats the frame's edge where the view leaves the picture. |
| `p` | `0.5` | probability that the transform is applied |

## Samples

Severity 1 to 5, left to right, from the severity gallery.

`mount_shift`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![mount_shift 1](https://desmoteo.github.io/surmentations/examples/mount_shift_0.webp) | ![mount_shift 2](https://desmoteo.github.io/surmentations/examples/mount_shift_1.webp) | ![mount_shift 3](https://desmoteo.github.io/surmentations/examples/mount_shift_2.webp) | ![mount_shift 4](https://desmoteo.github.io/surmentations/examples/mount_shift_3.webp) | ![mount_shift 5](https://desmoteo.github.io/surmentations/examples/mount_shift_4.webp) |

## References

- Hartley, R. and Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2nd edition. Cambridge University Press. [doi:10.1017/CBO9780511811685](https://doi.org/10.1017/CBO9780511811685)

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py) from the source; edit the docstring or that script, not this page. [All transforms](README.md).
