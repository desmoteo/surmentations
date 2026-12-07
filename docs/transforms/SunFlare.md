# `SunFlare`

> Compound, physically-motivated sun/light-source lens flare.

| | |
| --- | --- |
| Module | [`surmentations.lens.sun_flare`](../../src/surmentations/lens/sun_flare.py) |
| Stage | optics: in the lens |
| Needs depth | no |
| Annotations | untouched: the image only |

## Algorithm

```mermaid
flowchart TD
    SRC(["light source position"]) --> LINE["source to image-centre line"]
    LINE --> VEIL["veiling glare: broad scattered haze"]
    LINE --> HALO["halo: single-element reflection"]
    LINE --> GHOSTS["ghost chain: aperture-shaped, including past centre"]
    LINE --> STAR["diffraction starburst: FFT of the aperture"]
    LINE --> RING["dispersion corona: radius scales with wavelength"]
    LINE --> CCTV["dome scratches, sensor smear, window ghost, IR leak"]
    SRC --> FAN["a wiped dome's fan: each stroke's grooves a grating, a ray of spectra"]
    SRC --> DUST["dust on the dome: a veil brightest towards the sun, coarse grains as the aperture's discs"]
    COAT["quarter-wave AR coating"] --> TINT["ghost tint = product of residual reflectances"]
    TINT --> GHOSTS
```

## Model

Physically-motivated compound lens flare.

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

### Artefacts specific to surveillance cameras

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
    `wavelength / width` and colours it only weakly, since nothing of
    its pattern but the scale goes with the wavelength. A swath of them is
    a diffraction grating: it sends the sun's light off across the
    grooves, each wavelength to its own angle
    (`sin(theta) = m * wavelength / spacing`), so on the sensor the
    source throws a ray of repeated spectra, and where the orders overlap,
    the pale pinks and greens of a soap film.

    The dome is far inside the lens's focus, so a pixel gathers the light
    of the patch of dome it looks through, and what it has of the sun is
    what the grooves there turn through the angle between the sun and the
    direction it looks in. That whole angle is `theta`: a dome faces the
    lens wherever the lens looks through it. (A flat window has one
    normal, and its grooves obey
    `spacing * (sin(theta_m) - sin(theta_i)) = m * wavelength` about it;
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
    (`sensor_rgb`). It needs no sun
    in the picture: light from well outside the field of view is turned
    into it, and a frame can be covered by the fan of a sun that is
    nowhere in it.

12. **Dust on the dome, lit by the sun.** A dome out of doors carries dust,
    and each grain in the sun sends some of its light into the lens. This
    is the second term of the image a dirty lens forms (Gu et al. 2009):
    the scene, dimmed by what the layer absorbs, plus what the layer
    gathers from the light outside the picture and sends in, both blurred
    by the lens's defocus of a layer that close, `I = I0 (a * k) + Ia * k`.
    Under an overcast sky the light gathered is the whole sky's and
    `DirtSoil` draws it; under the sun it
    is the sun's, from one direction, and it is drawn here.

    A grain is centimetres from a lens focused at infinity, so it is not
    imaged as a grain: it is the aperture's disc, `k`, its light spread
    over a circle `aperture / distance` across, some degrees. Most dust
    is too fine and too much to show singly and makes a milky veil that
    takes the contrast out of the picture. The coarse grains show as
    discs, soft and wide behind an open iris and small behind one stopped
    down for the daylight. How many grains there are of each size falls
    off as it does on any surface dust has settled on, by the
    distribution cleanliness is specified with (IEST-STD-CC1246: the
    number over a diameter `D` goes as `10^(-0.926 log10(D)^2)`).

    A grain large against the wavelength sends half of what it scatters
    forwards, into a lobe about `wavelength / diameter` wide, 6 degrees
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

### A source outside the frame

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

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `flare_position` | `None` | `(x, y)` in normalized `[0, 1]` image coordinates, or `None` to pick a random position each call: in the upper half of the frame, where light sources typically appear, or outside it with `off_frame_probability`. A position outside `[0, 1]` puts the source outside the frame, so that only its ghosts, the tail of its glare and any streaks reach the picture. |
| `off_frame_probability` | `0.5` | when the position is random, the chance the source is placed outside the frame, past the top edge or the upper half of a side edge. A camera looking down at a road sees the sun out of frame more often than in it, and the flare it gets then is ghosts alone. |
| `off_frame_reach_range` | `(0.03, 0.5)` | how far past the frame's edge that source sits, along the line from the image centre, as a fraction of the half-diagonal. |
| `intensity_range` | `(0.8, 1.9)` | overall brightness multiplier for the whole flare. |
| `ghost_count_range` | `(4, 10)` | number of internal-reflection ghost copies. |
| `ghost_strength_range` | `(0.08, 0.8)` | how much light a ghost of the reference size (4% of the diagonal) adds, in linear light at an intensity of 1, drawn per ghost on a log scale. Each pair of surfaces reflects a different share of the light, so ghosts in one flare differ by an order of magnitude. A larger ghost spreads the same light thinner, as the square of its size, and a ring-shaped one gathers it at the rim. |
| `halo_radius_range` | `(0.15, 0.35)` | halo ring radius as a fraction of the image's half-diagonal. |
| `streak_probability` | `0.75` | chance of rendering the iris-diffraction starburst. |
| `aperture_blades_range` | `(5, 9)` | number of aperture blades, drawn per call. Sets both the ghosts' polygonal shape and the starburst's spike count (N spikes for an even count, 2N for an odd one). |
| `dispersion_ring_probability` | `0.45` | chance of rendering the rainbow diffraction ring. |
| `dispersion_ring_radius_range` | `(0.22, 0.6)` | its radius as a fraction of the image's half-diagonal. |
| `dispersion_ring_intensity_range` | `(0.1, 0.35)` | how strong the ring is. This is the vividly rainbow-edged annulus seen in strongly flared frames: a diffraction corona thrown by the aperture edge and by dust on the elements, whose radius scales *linearly with wavelength*, so it separates into spectral bands rather than being one tinted ring. |
| `lateral_chromatic_range` | `(0.05, 0.3)` | lateral chromatic aberration on the ghosts, as a fraction of a ghost's own size. The lens magnifies each wavelength slightly differently, so a ghost's channels land at different *positions* as well as different sizes — which is what puts warm colour on one edge of a ghost and cool on the other. |
| `chroma_shift_range` | `(0.01, 0.05)` | how far the red and blue channels of a ghost are scaled apart geometrically, which fringes its *edges* with colour. |
| `coating_wavelength_range` | `(460.0, 620.0)` | the wavelengths (nm) the lens's anti-reflection coatings are designed to cancel. A single-layer coating can only null one wavelength, so the residual reflection either side of it is strongly coloured — and since a ghost is a product of two such residuals, this is where its tint actually comes from. Real coatings cluster around the middle of the visible band, which is why flare ghosts run violet/amber/cyan rather than any hue at all. |
| `onion_ring_range` | `(0.0, 0.22)` | depth of the concentric "onion ring" texture inside defocused highlights, left by the diamond-turned mould of a cheap aspherical element. A signature of small surveillance lenses; a ground element shows none. |
| `sensor_smear_probability` | `0.25` | chance of rendering CCD vertical smear. |
| `sensor_smear_strength_range` | `(0.05, 0.35)` | how bright that column is. |
| `sensor_smear_width_range` | `(1.5, 7.0)` | its width in pixels. The classic full-height stripe through a bright light in older surveillance footage — charge leaking into the vertical shift register during transfer, so it is uniform down the whole column and hard-edged. Set the probability to 0 to model a CMOS camera, which smears differently (rolling-shutter skew) and not like this. |
| `scratch_count_range` | `(0, 7)` | number of scratch streaks from a scuffed dome or weather window. Distinct from the iris starburst: arbitrary angles, arbitrary count, unequal lengths — a scratch scatters light perpendicular to its own length, and no two scratches match. |
| `scratch_strength_range` | `(0.04, 0.3)` | how brightly those scratches scatter. |
| `ir_leak_probability` | `0.3` | chance of rendering IR-cut leakage. |
| `ir_leak_strength_range` | `(0.05, 0.3)` | its strength. A day/night camera swings its IR-cut filter out at night and silicon stays sensitive past 700 nm, so a hot source blooms magenta-red over a wider radius than the visible glare. |
| `window_ghost_probability` | `0.35` | chance of a flat-window secondary ghost. |
| `window_ghost_offset_range` | `(0.03, 0.14)` | its displacement as a fraction of the half-diagonal. A plane protective window reflects a few percent at each face and returns a faint displaced copy of the source — **not** on the source-to-centre line, since the offset comes from the window's thickness and tilt rather than from the optical axis. |
| `wipe_fan_probability` | `0.3` | chance of the fan of coloured rays a wiped dome throws. A cloth leaves swaths of fine, nearly parallel grooves along each stroke, and a swath is a diffraction grating: it throws a ray across its grooves, one spectrum after another along it, paling to pinks and greens where they overlap. The strokes lie side by side, so the fan is an even field of light whose colour changes from ray to ray and every few degrees along one. It leaves the source both ways and reaches across the frame, from a sun inside it or well outside, as far as a right angle from the sun. |
| `wipe_fan_strength_range` | `(0.04, 0.3)` | how much light the fan's bright rays add where the fan is in the frame, in linear light at an intensity of 1. A ray's first order is a few times that. |
| `wipe_fan_spread_range_deg` | `(8.0, 40.0)` | how far the rays' directions spread either side of the fan's axis, in degrees: how much the strokes of the cloth differ in direction. The axis is drawn through a random point of the frame, so that the fan is in the picture. |
| `wipe_groove_spacing_range_um` | `(2.5, 10.0)` | the spacing of the grooves a cloth leaves, in micrometres, drawn per call on a log scale; each stroke's is a tenth or so off it. It sets where the colours fall: green of the first order lies at `asin(0.54 / spacing)` off the source, 12 degrees at 2.5 um and 3 at 10, with the orders that much closer together. At 2.5 um a ray is two or three long spectra; at 5 and over it is patches of pink and green a few degrees long, paling to white past the sixth order. So the colour reaches as far from the sun as the grooves are fine: 60 degrees and more at 3 um, 20 at 10. |
| `horizontal_fov_range_deg` | `(60.0, 100.0)` | the camera's field of view, drawn per call, which turns those angles into pixels and a sun's place past the frame's edge into how far off the axis it is. Where the scene's is known it is used in its place. |
| `dust_scatter_probability` | `0.5` | chance the dome carries dust for the sun to light: a veil over the frame, brightest towards the sun, from a sun inside the frame or outside it. |
| `dust_scatter_strength_range` | `(0.04, 0.3)` | how much light the dust adds where it is brightest in the frame, in linear light at an intensity of 1. |
| `dust_grain_count_range` | `(200, 5000)` | how many grains coarse enough to show singly lie on the part of the dome the frame looks through, drawn per call on a log scale. The fine dust, which is most of it, is an even veil whatever this is; a few hundred coarse grains are faint separate discs over it, and a few thousand a mottle that carries a fifth of the light or more. |
| `aperture_diameter_range_mm` | `(0.3, 2.5)` | the lens's entrance pupil, drawn per call. A grain is its disc: 2.5 mm, an open iris, spreads each over a twentieth of the frame's width, and 0.3 mm, an iris stopped down for the sun, over a hundred and fiftieth, a speckle. |
| `glint_starburst_probability` | `0.5` | chance that the frame's glints, the sun's image in chrome and glass, each have the iris's starburst. They are the frame's own small patches clipped to white: a frame with none is left as it is. All have the spikes of the one iris, `aperture_blades_range`'s, at the angle the sun's own starburst has. White text burned into a frame is clipped and small as well, so a flare belongs before the overlay, as the lens is. |
| `glint_starburst_strength_range` | `(0.15, 0.6)` | how much light the spikes add where they leave the largest glint, in linear light at an intensity of 1. A smaller glint's are fainter, and so shorter. |
| `p` | `0.5` | probability that the transform is applied |

## Samples

Severity 1 to 5, left to right, from the severity gallery.

`sun_flare`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![sun_flare 1](https://desmoteo.github.io/surmentations/examples/sun_flare_0.webp) | ![sun_flare 2](https://desmoteo.github.io/surmentations/examples/sun_flare_1.webp) | ![sun_flare 3](https://desmoteo.github.io/surmentations/examples/sun_flare_2.webp) | ![sun_flare 4](https://desmoteo.github.io/surmentations/examples/sun_flare_3.webp) | ![sun_flare 5](https://desmoteo.github.io/surmentations/examples/sun_flare_4.webp) |

`wiped_dome`

| 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| ![wiped_dome 1](https://desmoteo.github.io/surmentations/examples/wiped_dome_0.webp) | ![wiped_dome 2](https://desmoteo.github.io/surmentations/examples/wiped_dome_1.webp) | ![wiped_dome 3](https://desmoteo.github.io/surmentations/examples/wiped_dome_2.webp) | ![wiped_dome 4](https://desmoteo.github.io/surmentations/examples/wiped_dome_3.webp) | ![wiped_dome 5](https://desmoteo.github.io/surmentations/examples/wiped_dome_4.webp) |

## References

- Hullin, M., Eisemann, E., Seidel, H.-P. and Lee, S. (2011). Physically-based real-time lens flare rendering. *ACM Transactions on Graphics* 30(4) (SIGGRAPH). [doi:10.1145/1964921.1965003](https://doi.org/10.1145/1964921.1965003)
- Talvala, E.-V., Adams, A., Horowitz, M. and Levoy, M. (2007). Veiling glare in high dynamic range imaging. *ACM Transactions on Graphics* 26(3) (SIGGRAPH). [doi:10.1145/1275808.1276424](https://doi.org/10.1145/1275808.1276424)
- Born, M. and Wolf, E. (1999). *Principles of Optics*, 7th edition. Cambridge University Press. [doi:10.1017/CBO9781139644181](https://doi.org/10.1017/CBO9781139644181)
- Werner, S., Velinov, Z., Jakob, W. and Hullin, M. B. (2017). Scratch iridescence: wave-optical rendering of diffractive surface structure. *ACM Transactions on Graphics* 36(6), 207. [doi:10.1145/3130800.3130840](https://doi.org/10.1145/3130800.3130840)
- Jiang, J., Liu, D., Gu, J. and Süsstrunk, S. (2013). What is the space of spectral sensitivity functions for digital color cameras? *IEEE Workshop on Applications of Computer Vision (WACV)*, 168-179. [doi:10.1109/WACV.2013.6475015](https://doi.org/10.1109/WACV.2013.6475015)
- Gu, J., Ramamoorthi, R., Belhumeur, P. and Nayar, S. (2009). Removing image artifacts due to dirty camera lenses and thin occluders. *ACM Transactions on Graphics* 28(5) (SIGGRAPH Asia). [doi:10.1145/1661412.1618490](https://doi.org/10.1145/1661412.1618490)
- Dittman, M. G. (2002). Contamination scatter functions for stray-light analysis. *Proceedings of SPIE* 4774, 99-110. [doi:10.1117/12.481666](https://doi.org/10.1117/12.481666)
- IEST-STD-CC1246, Product cleanliness levels: the particle size distribution, as the NIST SCATMECH library documents it. [link](https://pages.nist.gov/SCATMECH/docs/sizedistribution.htm)
- Bohren, C. F. and Huffman, D. R. (1983). *Absorption and Scattering of Light by Small Particles*. Wiley. [doi:10.1002/9783527618156](https://doi.org/10.1002/9783527618156)

---

Generated by [`docs/make_transform_pages.py`](../make_transform_pages.py) from the source; edit the docstring or that script, not this page. [All transforms](README.md).
