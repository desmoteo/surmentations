# How it works

What each effect actually models, and why it is built that way. This is the
explanatory companion to the API docs in the README: read it to decide which
knobs matter for your data, or before changing a model.

Two documents sit either side of it. [`plan.md`](../plan.md) is the design
record and roadmap. [`physical_review.md`](physical_review.md) is a critical
audit of whether the implementation lives up to what is described here — it
is the honest counterweight, including the places where it did not.

---

This page is the map. Each transform also has a page of its own in
[`transforms/`](transforms/README.md): its algorithm as a diagram, the full
model, every parameter and the references.

## 1. The shape of the library

Every effect is an Albumentations transform, and all but three are
image-only: `RollingShutter` and `CameraVibration` move pixels and carry
masks, boxes and keypoints with them, and `OnScreenOverlay` drops the
boxes its privacy masks hide. They divide into those that need to know
how far away things are, and those that do not.

```mermaid
flowchart TD
    subgraph depthless["Camera-local — CPU only, no depth"]
        WD[WaterDroplets]
        DS[DirtSoil]
        SF[SunFlare]
        HO[HousingOccluders]
        SW[SpiderWeb]
        ON["More on the housing<br/>IrDomeGlare, FrostOnGlass, SnowOnHousing,<br/>LensTamper, FoliageIntrusion, FocusShift"]
        LIT["Lit by the camera at night<br/>NightRain, NightSnow, NightInsects"]
        CAM["Camera / ISP / link<br/>13 transforms"]
    end
    subgraph depthful["Depth-conditioned — needs CUDA"]
        FOG[RandomFog]
        RAIN[RandomRain]
        SNOW[RandomSnow]
        AIR["GroundFog, LocalPlumes, HeatShimmer"]
        CS[CastShadows]
        IR[NightIrMode]
    end
    IMG[/input image/] --> EST["DepthAnythingV2Estimator"]
    EST --> PROV[[SharedDepthProvider]]
    PROV --> depthful
    IMG --> depthless
```

The split matters for deployment: a pipeline built only from the
camera-local group runs anywhere, in a `DataLoader` worker, with no GPU.
Adding anything depth-conditioned makes CUDA a hard requirement — `DepthAnythingV2Estimator`
raises immediately rather than falling back to a CPU path slow enough to
wreck a training step.

---

## 2. Two invariants that hold everywhere

### Compositing happens in linear light

Scattering, flare and bloom add **radiance**. sRGB values are not radiance —
they are radiance through a ≈2.2 power curve. Adding on top of the encoded
values lifts mid-tones far too much, which is a large part of why synthetic
weather usually looks like a flat white wash.

```mermaid
flowchart LR
    A["sRGB uint8"] -->|to_linear_unit| B["linear float32"]
    B --> C["all physics here:<br/>transmission, airlight,<br/>streaks, ghosts, gain"]
    C -->|from_linear_unit| D["sRGB uint8"]
```

`utils/photometry.py` owns the conversion, via LUT for 8-bit input. It
rounds rather than truncates on the way back — truncating biased every
transform by −0.25 levels, which is invisible in one pass and not in twelve.

### Quantities that follow from others are derived, not exposed

A rain rate is a choice. A drop count is not — it follows. Exposing both
would allow a frame with a downpour's haze and a drizzle's streaks.

```mermaid
flowchart TD
    R["rain_rate_mm_h<br/>(drawn)"] --> MP["Marshall-Palmer slope Λ"]
    MP --> N["number density N₀/Λ·e^(−ΛD)"]
    MP --> SIZE["drop diameters"]
    N --> CNT["particles in the frustum"]
    SIZE --> V["terminal velocity<br/>Atlas-Ulbrich"]
    V --> LEN["streak length = f·v·T/z"]
    SIZE --> W["streak width = f·D/z"]
    V --> AL["opacity α = D/(v·T)<br/>Garg and Nayar"]
    R --> VIS["visibility V = 1.9·R^−0.63"]
    VIS --> BETA["extinction β = 3.912/V"]
    BETA --> VEIL["veil transmission e^(−βz)"]
```

The same shape holds for snow (Gunn-Marshall sizes, Locatelli-Hobbs fall
speed) and for fog (β straight to Koschmieder). `physical_review.md` checks
these chains numerically against the logged draws; they close to float
precision.

---

## 3. Depth: estimate once, share everywhere

Monocular depth costs ~85 ms on a 1024 px frame. Estimating it per transform
is the single most expensive mistake available in a pipeline here.

```mermaid
sequenceDiagram
    participant C as A.Compose
    participant F as RandomFog
    participant R as RandomRain
    participant P as SharedDepthProvider
    participant E as DepthAnythingV2Estimator

    C->>F: apply(image)
    F->>P: get_depth(image)
    P->>E: estimate(image)
    E-->>P: relative depth 0..1
    P-->>F: depth
    F-->>C: fogged (a new array)
    F->>P: carry(image, fogged)
    Note over P: fogged shows the same scene
    C->>R: apply(fogged)
    R->>P: get_depth(fogged)
    Note over P: known scene → no estimate
    P-->>R: the clean frame's depth
```

Construct **one** provider and pass that instance to every depth-conditioned
transform.

A transform returns a new array, so the second depth-conditioned transform in
a chain never sees the array depth was estimated for. Recognising an image by
the array alone therefore shares nothing: every depth-conditioned transform
that fires pays for its own estimate. (The loss is cost, not accuracy — depth
re-estimated from a fogged frame differs by only 1–3%, and by up to 5.5%
behind droplets.) So each
transform reports its output back, and the provider records that it shows a
scene it already holds depth for. Depth belongs to the scene's geometry, which
no appearance-only effect changes.

The chain ends at `RollingShutter` (it moves pixels) and at any transform from
outside this library (it might). The next request then estimates afresh: the
slower path, never a wrong answer. `provider.carry(before, after)` vouches for
a step of your own.

An image is recognised by identity — through a weak reference, **not**
`id()` — plus a sparse fingerprint of its pixels. The distinction is not
pedantic. CPython gives a freed object's address to the next allocation of the
same size, so in a `Dataset.__getitem__` that loads, transforms and returns,
every frame has the previous frame's `id`; keyed on that, 51 of 60 consecutive
frames were rendered with another image's depth. The fingerprint covers the
case a weak reference cannot: a buffer overwritten in place, as
`capture.read(frame)` does in a video loop. Nothing is kept across samples —
a scene is dropped as soon as its arrays are freed.

### From relative depth to metres

Depth Anything predicts a **disparity**-like quantity — larger means nearer,
and disparity goes as `1/z`. So the estimator inverts it rather than
flipping it linearly, then `to_pseudo_metric` maps the result onto a near
and a far plane.

```mermaid
flowchart LR
    RAW["model output<br/>(larger = closer)"] --> NORM["min-max normalise"]
    NORM --> INV["z ∝ 1/(d + offset)"]
    INV --> REL["relative depth 0..1"]
    REL --> PM["to_pseudo_metric<br/>near + rel·(far − near)"]
    PM --> M["pseudo-metres<br/>default 3 → 50 m"]
```

The near plane is not decoration. Mapping onto `[0, far]` put the nearest
scene point at **zero metres**, a singularity for anything inverse-square:
night mode's illuminator saw a 27 778× near:far irradiance ratio instead of
278×. Both planes are overridable when you know your scene's real scale.

### Surface normals, and what settles on what

Snow lands on surfaces that face **up** — not on surfaces near the bottom of
the frame. Back-projecting depth through a pinhole gives a 3-D point per
pixel, and the normal is the cross product of its two tangent derivatives.

```mermaid
flowchart TD
    D["depth z"] --> P3["P = ((u−cx)z/f, (v−cy)z/f, z)"]
    P3 --> TAN["∂P/∂u, ∂P/∂v"]
    TAN --> NRM["n = normalise(∂P/∂u × ∂P/∂v)"]
    NRM --> ORI["orient toward the camera<br/>sign of n dot P"]
    ORI --> UP["upward = max(0, n·up)"]
    UP --> SNOWACC["snow accumulation: upward^falloff"]
    UP --> WET["road wetness: upward^falloff"]
    UP --> SHAD["cast shadows: land on surfaces"]
    UP --> HOR["horizon_row: fit 1/z vs row"]
```

Orientation must use `n·P < 0`, not `n_z > 0`: a horizontal ground plane has
`n_z == 0` exactly, so the naive test leaves the single most important
surface in the scene arbitrarily signed.

Apply the falloff exponent **before** thresholding. A distant flat plane's
normal points at the camera, so `n·up` there equals `sin(pitch)` and crosses
a lenient threshold at about 18° of downward tilt — past which a raw mask
swallows the sky.

### What depth does not say: what a pixel is, and where the camera stands

Depth is how far away. It is not *what*: a car two hundred metres off is a
smooth bump with the road's own orientation, and from above a tree's crown
is level ground. And it is not *from where*: "up" in the diagram above
needs the camera's pitch and field of view, which every transform used to
draw for itself, and the metres above are two numbers given by hand.

A provider can work out both alongside depth, once per scene, and is asked
for them the same way (`surmentations.perception`):

```mermaid
flowchart TD
    F["the frame a pipeline is given"] --> D["depth, and the disparity it was made from"]
    F --> L["scene labels: road, sky, vegetation, vehicle ..."]
    D --> G["installation geometry"]
    L --> G
    G --> HOR["horizon and roll: the ground's disparity plane meets the sky's"]
    G --> CAM["one camera per scene: field of view, pitch"]
    G --> MET["metres: the ground's disparity against its known distance"]
    L --> USE["what is ground, what is sky, what is a leaf"]
    CAM --> T["every transform that asks"]
    HOR --> T
    MET --> T
    USE --> T
```

Both are optional, and both are evidence: a label can take an object off
the ground or put a road on it and decides nothing else, and what the
geometry cannot tell from one picture it leaves open.
[`scene_understanding.md`](scene_understanding.md) has what each effect does
with them and how far the estimates can be trusted.

---

## 4. Atmosphere

### Fog — Koschmieder, per channel

The simplest of the three, and the template for the other two. Radiance
reaching the camera is the scene attenuated along the path plus airlight
scattered into it.

```mermaid
flowchart LR
    B["beta drawn"] --> BR["beta per channel"]
    Z["depth z"] --> OD["optical depth tau = beta z"]
    BR --> OD
    OD --> CAP["cap tau on sky pixels"]
    CAP --> T["transmission e^-tau"]
    IMG["scene L"] --> OUT["L t + A (1 - t)"]
    T --> OUT
    A["airlight A, estimated or given"] --> OUT
```

Two details earn their place. The **per-channel gamma** makes extinction
wavelength-dependent, so fog is not perfectly grey — Mie scattering off
larger droplets is near-neutral, haze off smaller particles is not. The
**sky cap** stops the sky flattening to pure airlight and losing its
gradient, since the depth model has no meaningful distance for it anyway.

### Rain — a volume of drops in front of the lens

Rain is not a texture. It is a population of drops in a frustum of air, each
imaged as a motion-blurred streak.

```mermaid
flowchart TD
    RATE["rain_rate_mm_h"] --> MP["Marshall-Palmer slope"]
    MP --> POP["population in the frustum"]
    GEO["FOV and distance range"] --> VOL["frustum volume"]
    VOL --> POP
    POP --> CUT{"projected width at least min_streak_width_px?"}
    CUT -->|yes| DRAW["draw as a streak"]
    CUT -->|no| VEILED["left to the veil"]
    DRAW --> OCC["occupancy layer"]
    OCC --> ALPHA["coverage = 1 - e^-occupancy"]
    RATE --> VIS["visibility to beta to e^-beta z"]
    VIS --> VEIL["veil over the scene"]
    VEIL --> WET{"wet ground?"}
    WET -->|yes| FRESNEL["darken diffuse, plus Fresnel mirror about the road's far end;<br/>the traffic's lamps and spray"]
    WET -->|no| LAST
    FRESNEL --> LAST["streaks over everything, last"]
    ALPHA --> LAST
    LAST --> DONE([output])
```

**The order is that of the scene, from the far end to the lens.** The veil
is the rain too far off to resolve, between the camera and the scene. The
wet road, the traffic's lamps and its spray are in the scene. The streaks
are the drops near enough to see one by one, most of them within a few
metres of the lens, and nothing in the scene is in front of them: they are
drawn last, over everything else. They used to be drawn with the veil, and
the road was then wetted and the spray laid over them, so rain in front of
a wet road was darkened and mirrored with it and rain in front of spray was
painted out. The camera's exposure still counts them: it is set from the
veiled frame and the share of it the streaks will cover.

**The veil is not fog.** The streaks are the drops within a few metres of
the lens; the rest is a veil, their average, and an average is the same
grey in front of every pixel at one distance. It is the average of a
countable number of things. Between the last drop drawn and the distance
at which there are thousands in front of every pixel, the air holds a few
drops a pixel, then tens, and their number varies from pixel to pixel as a
count does, by its own square root
([`far_field_texture`](../src/surmentations/utils/precipitation.py),
`distant_rain_range`). So the veil's thickness is given that grain, in
bands of distance that double: a band at distance `z` and depth `dz`
holds `N (z / f)^2 dz` drops in the column of air one pixel looks down,
`N` being the drops in a cubic metre and `f` the focal length in pixels;
its veil varies by one over the square root of the effective number of
them, a sixth of the count, since extinction goes with the square of the
diameter. Where that number is under one, the band is counted out drop by
drop, as a scatter of dots; above it, it is a grain. The grain is as long
as the drops fall during the exposure and slants with the wind. Each band
counts only for the part of it that lies in front of what the pixel shows,
which is what puts the scene's depth into the rain: none in front of a
near wall but what was drawn there, all of it in front of the far end of a
road. Over that the far veil hangs in sheets, thicker in one place than
another by a fifth. `RandomSnow` does the same with flakes
(`distant_snow_range`), whose grain is a speckle; and at night the glow of
what the illuminator lights and the lens cannot resolve has the grain of
the nearest band of it (`backscatter_grain_range` on `NightRain` and
`NightSnow`). Left, the veil even; right, with its grain:

![the far field of rain and snow](https://desmoteo.github.io/surmentations/assets/road_surface/far_field.webp)

The **resolvability cut is on projected width, not diameter**. A 2 mm drop
at 1 m is 0.7 px wide and worth drawing; the same drop at 20 m is 0.035 px
and is not. Cutting on diameter instead truncated the population unevenly
and broke severity monotonicity.

Drop distance is sampled **volume-uniformly** and is unrelated to the scene
depth behind it — a falling drop is in the air in front of the scene.
Reading a drop's scale off the depth map made streaks shrink over distant
sky and swell over near road, i.e. pasted onto surfaces rather than falling
through air.

What a streak looks like is the camera's doing more than the weather's, so
the camera's **exposure is modelled, not drawn**. The light level and the
aperture are drawn; the shutter time follows from the metering equation,
`T = K N² / E`, held within what the shutter can run. That gives the
correlation a real camera has and two independent ranges do not: stopped
down, a long shutter and long thin streaks a percent opaque; wide open, a
short one and soft near-opaque flecks. A 2 mm drop is 22 cm of streak at
1/30 s and 3 mm of travel at 1/2000 s, with the same light deposited either
way. At night under street lighting the meter pins the shutter at its slow
end, which is why night rain is always long streaks.

Coverage compounds as `1 - e^-occupancy` because drops crossing one pixel
during the exposure occlude independently: the fractions of the exposure
they are *absent* for multiply.

Wet ground is masked by surface orientation, not by image rows, and its
reflectance is Fresnel over the depression angle below the horizon — mirror-
bright toward the horizon, dark and matte underfoot. A single blend weight
cannot produce that gradient in either direction.

Four more things decide whether it reads as wet, and each was missing at
some point:

- **Dark surfaces darken most.** Light scattered inside a wet surface is
  partly turned back at the water over it for another pass at being
  absorbed. Asphalt loses about half its brightness, white paint almost
  none, and colours deepen because the weak channels fall furthest
  (`wet_albedo`). A flat multiplier greys the markings instead.
- **A reflection lies under the thing reflected.** A compact object
  standing on the road is mirrored about its own foot, for as far down the
  road as it is tall. Mirrored about the horizon, a car's reflection lands
  far below it, under nothing; mirrored about its foot with no limit, every
  car and lamp post rules a stripe down the whole road.
- **Everything else is mirrored about the road's far end, and seen from
  the horizon.** Two rows, not one (`ground_horizon`). Where the road ends
  inside the frame it ends at something, a bridge, a hedge, a row of houses
  or the horizon itself, and that stands on the ground there. The far end
  is found by following the ground up the frame for as long as it keeps
  getting further away: a hedge's top and a roof face upwards too, but they
  are nearer than the ground behind them. The horizon, which the
  reflectance is measured from, is at the far end or above it by what the
  depth of the road's two ends says. Fitting it from inverse depth alone
  is exact for metres and was forty to three hundred rows out on monocular
  depth, which places far ground too near: a road mirrored itself, and a
  night street's lamps fell above the road and left nothing on it. Where
  the provider knows how the camera is mounted, the horizon is the
  camera's.
- **What stands on the road is not road.** A car a hundred metres off is a
  smooth bump in the depth map with the road's own orientation, and was
  darkened and painted with reflections along with it. It is told by two
  things together (`standing_objects`): it is nearer than the ground round
  it, which a pool of lamp light or a reflection already in the road is
  not, and within reach of that bump it does not look like the road beside
  it, which the road at its wheels does. A provider with scene labels adds
  the network's word for it: a labelled vehicle is dry whatever the depth
  map and the colours say. And what is too small and too far for any depth
  map to show standing, the traffic at the far end of a motorway, is told
  by being unlike the road immediately round it (`small_things`): the far
  end is where the road is most nearly a mirror, and those cars were being
  painted out with sky.
- **Film and puddles are different mirrors.** The film is as rough as the
  road: it smears a reflection a long way down the road and its
  reflectance rises sooner towards the horizon. Most of its facets lie
  nearly flat and a few are steep, so the smear has two parts: a bright one
  close under the thing reflected and a long, narrow, faint one running on
  towards the camera, which is the streak a street lamp lays down a wet
  road. A lamp is taken to be far brighter in that streak than the clipped
  pixels that record it, or spread that thin it would not show. Standing water
  (`puddle_coverage_range`), laid out in ground coordinates so it
  foreshortens with the road, is smooth and mirrors the sky cleanly.
- **Soaked is dark.** Aged asphalt measures 0.12-0.18 dry and 0.05-0.07
  wet, and the road in a sunlit photograph has further to fall than that.
  The top of the ground ladder stopped at half the dry brightness, the film
  was given 60% of a smooth surface's reflectance where it is now 75%, and
  a soaked road came out as a dry one a shade darker: nothing in it said
  wet. At night the same road reflected no lamp, because the test for what
  is a lamp asked a ragged clipped outline to fill its box as a disc does.
- **A road has lanes, and things lie along them.** Where the scene's
  labels say what is road, its own coordinates are read off its mask and
  its lanes off the paint and the vehicles: water stands in the wheel ruts
  and the gutters, settled snow is worn into tracks, and vehicles trail
  spray along their own heading. See [`road_surface.md`](road_surface.md).
- **The whole road is wet, and stays dark.** Level ground now carries the
  full effect up to the foot of each object, where estimated normals used
  to leave it at 40-70% with a dry outline round every car; and the
  exposure correction runs before the ground, not after, where it handed
  the darkening back.

### Snow — the same skeleton, different constants

```mermaid
flowchart TD
    RATE["snowfall rate, melted-equivalent mm/h"] --> GM["Gunn-Marshall slope"]
    GM --> DM["melted diameter D"]
    RHO["snow density"] --> CONV["D_phys = D (rho_w/rho_s)^(1/3)"]
    DM --> CONV
    CONV --> SIZE["physical flake size, 2-4x the melted one"]
    SIZE --> PROJ["project, defocus, smear"]
    RATE --> VEIL["V = 0.6/R to beta"]
    DEPTH["depth and normals"] --> ACC["upward^falloff x patchiness"]
    ACC --> SETTLE["settled snow"]
    VEIL --> COMP["composite: veil, settled snow, then flakes last"]
    SETTLE --> COMP
    PROJ --> COMP
```

The flakes are drawn last, for the reason the rain's streaks are: they are
in the air near the lens, in front of the ground and what has settled on
it. Drawn first, as they used to be, they were buried under the settled
snow wherever it lay.

The melted-equivalent conversion is the step that decides whether snow is
visible at all. A snowflake's *physical* diameter is 2-4x its melted-water
equivalent because snow density is 30-100 kg/m3 against water's 1000.
Omitting it renders flakes at raindrop sizes, which at these distances means
sub-pixel, which means invisible.

Settled snow shares its reading of the ground with wet roads
(`utils/ground.py`): level ground carries the full covering, up to the foot
of whatever stands on it. Three things are its own.

- **Foliage is not ground.** From above a canopy reads as level and was
  covered into a grey smear. Vegetation with relief in it, light and
  shadow at every scale, is a canopy and takes snow in clumps on the parts
  that catch the light; flat vegetation is a lawn and is buried. At night
  nothing is green, and a tree is told by its "level ground" coming and
  going from patch to patch.
- **A car is not ground either.** A connected patch of level surface a
  car's width across is a roof or a bonnet, and `vehicle_cover_range` says
  how much snow it keeps: none for moving traffic.
- **Snow is lit by the light on the spot, with a floor.** The light on a
  patch is what it sends back over a typical albedo, but black asphalt
  sends back a quarter of that and snow shaded by it was grey. By day the
  frame's own illuminant puts a floor under the estimate; at night the
  floor is low, so snow stays dark where no lamp reaches. The cost is
  that shadows falling on daylit snow all but vanish: a dark patch of
  ground is either shaded or dark, and nothing here tells which.
- **It takes the colour of the light when the light has one.** Under
  sodium lamps the whole frame is orange, and so is the snow.

How much has settled is not set by how hard it is snowing: see
`GROUND_SEVERITY`.

---

### What the photograph does not say: sky, veil colour, paving, light

Four things every weather model needs and no depth map gives.

**Where the sky is.** Not at the far plane: the depth network puts sky at
mid-range in most frames and, over a skyline, nearer than the buildings
under it. What sky reliably is, is featureless, all at *one* depth to three
decimals, and reachable from the top of the frame (`utils/sky.py`). Found
that way it is lifted to the far plane, so fog thickens up into the sky
instead of stopping at the roofline. A provider with scene labels answers
this directly, and the sky is then what the network called sky.

**What colour a veil is.** The horizon sky's. It used to be read off the
frame's brightest pixels, which at night are lamps. Now it is read off the
sky where there is one — at its bright end and mostly desaturated, because
droplets scatter all colours alike — and where there is none it is inferred
from the frame's mean and a typical albedo (`utils/color.py`).

**What is paving.** Rain's mirror goes on level ground that is not green
vegetation; with scene labels, on what is named as paving and off what is
named as a vehicle, a person, a tree or a lawn. And where a reflection's source row is above the frame the road
reflects that sky estimate; repeating the top row, as it did, drew vertical
stripes down any steeply viewed road.

**What the light is.** Rain and snow fall from cloud. In step with the rate,
the frame is pulled towards its local average (the direct beam is gone, so
shadows fill), desaturated, and its sky turned to even grey
(`utils/overcast.py`). Shadow edges already in the photograph stay.

## 5. Optics — things on or in the lens

### Water droplets: a droplet is a lens, not a blur

```mermaid
flowchart LR
    LOBES["drops, merged lobes, runners"] --> SURF["one height field over the pane"]
    SURF --> SNELL["Snell + Fresnel at the water-air surface"]
    SNELL --> REFR["refracted picture, dark rim where light cannot escape"]
    REFR --> DISC["aperture disc: blur(alpha x refracted)"]
    FILM["condensation film"] --> SCAT["scatter the scene's own light: soften, glow, veil"]
    SCAT --> OUT([composite])
    DISC --> OUT
```

The camera is focused metres away and the water is centimetres from its
lens. Three things follow, and each replaces something that used to be
painted on.

**Sharpness is the aperture's, not a parameter.** Focused at infinity, a lens
images any point on the glass as a disc whose diameter *on the glass* equals
its entrance pupil. A drop is therefore sharp only if it is much wider than
the aperture: behind the 2.5 mm pupil of a 4 mm f/1.6 lens a 0.6 mm bead is
spread over seventeen times its own area, and the same bead behind an iris
stopped to 0.5 mm is nearly crisp. Rays that miss the water still see the
scene undisturbed, so the image is `(1 - blur(alpha)) * scene +
blur(alpha * refracted)`: small drops fade into the scene instead of becoming
blurry pictures.

**All the water is one surface.** Each drop is a lobe of a single height
field, and lobes that touch merge through a smooth union — a peanut for two
drops caught mid-coalescence. No large drop is the same shape as another.
How far one departs from a round cap follows its size against the capillary
length (2.7 mm): fine beads are round because surface tension makes them so,
while a large pinned drop keeps the lopsided outline its contact line was
left with, wider and deeper towards its lower edge. A runner is a head of
that kind plus whatever it trails, drawn row by row: a blunt slug that has
just let go, a pear, or a thread that swells into bulges and breaks into
beads from its far end, with two uneven sides and a centreline that follows
its track. One remap of the
frame through the field's slope does the refraction: Snell's law gives the
deflection, and because a convex surface turns rays towards its own centre
the picture inside a drop comes out inverted whenever the lens is further
behind the glass than the drop's focal length, `r / (c (n - 1))`. Past 48.8°
of surface tilt the ray cannot leave the water at all; that band of total
internal reflection is the dark outline, and it is wider on a steeper drop.

**Nothing is lit by a light that is not there.** A camera behind the glass
never sees a specular highlight off the outside of a drop. What it sees as a
glint is the refracted image of a bright source, so glints are relative to
the scene's own brightest light and a black frame stays black. The exception
is the camera's own infrared ring (`illuminator_glow_range`): on, the film
scatters it back as a veil and each drop returns it from its rim.

Condensation works the same way. Its droplets are far below the aperture
disc, so it can only scatter, and scattering redistributes the light arriving
at the glass: a narrow lobe that softens, a mid-range one that puts a glow
round each lamp, and a wide one that veils. By day that is a milky loss of
contrast; at night the frame stays dark and the lamps bloom. The film itself
is one region clearing outward from the warmest point of the glass, not a
scatter of patches.

Whether a droplet slides still follows from physics: below the capillary
length, surface tension holds it; above it, gravity beats contact-angle
hysteresis. A runner's track meanders in short sideways jogs, wipes the film
off the glass, swallows the drops in its path and leaves a few beads behind.

### Dirt: scattering, not paint

```mermaid
flowchart LR
    M["grime mask plus per-deposit albedo"] --> W["weight"]
    IMG["scene"] --> PSF["wide heavy-tailed PSF, sum of Gaussians"]
    IMG --> HL["highlight-weighted bright pass"]
    HL --> PSF
    PSF --> LERP["lerp scene to scattered, by weight"]
    W --> LERP
    LERP --> ABS["times deposit albedo"]
```

Dirt sits far outside the depth of field, so it never resolves as a shape —
it **redistributes** light. The whole effect is a lerp toward an
energy-conserving blur, which is why it cannot blow out the way an additive
bloom can (and did). Highlights are weighted up *inside* the scattered term,
because forward scatter off dust is strongly intensity-dependent. That keeps
the defining behaviour: grime is nearly invisible in flat light and awful the
moment a bright source is near frame.

It is also not one substance. Deposits carry their own albedos, drawn per
smudge, spanning hue 30-52 degrees at 1-45% saturation — grey dust through
yellow pollen to brown road spray.

And it is **lit from everywhere**, not only from where the camera looks. The
forward peak of the scattering is what smears a lamp across the grime, but
40% of what a deposit sends the lens comes from wide angles: the whole
hemisphere in front of the glass, most of which is outside the frame and, by
day, mostly sky. So the light scattered in is the forward part from the
scene around the pixel plus the frame's mean radiance times `ambient_light`,
how much brighter the surroundings are than the view. Without that term a
patch of grime over asphalt was replaced by a blur of the same asphalt, and
the effect was close to invisible on a daylit scene. Under the patches sits
an even `dust_film`, what settles from the air rather than what splashes.

### Sun flare: a chain of distinct phenomena on one line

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

Ghosts line up along the source-to-centre line because each internal
reflection roughly mirrors the ray through the optical axis — including
*past* the centre on the opposite side. Their colour is not decorative: it
is the product of the residual reflectances of the surfaces the light bounced
off, so a six-bounce ghost is tinted differently from a two-bounce one, and
moving the source changes the angle of incidence and blue-shifts the
coating's notch.

The dispersion ring integrates over 48 wavelengths rather than tinting three
rings, because sampling it at R, G and B gives three discrete coloured rings
instead of a continuous spectrum.

The sun need not be in the frame. Half the random flares put it past the top
edge or beside the upper half of the frame, as a camera looking down at a road
mostly sees it, and then the flare is its ghosts alone: tinted polygons on
the road, opposite a sun that is nowhere in the picture. That only works
because ghosts are added in linear light, after the rest of the flare is
decoded. Drawn on the sRGB-encoded canvas with the glare, a ghost was
decoded to a level or two of light wherever no glare lay under it, so a sun
out of frame left nothing visible. A ghost carries a fixed amount of light,
spread over its polygon, so a large one is faint and a ring has it at the
rim. The CCD smear is dropped for a sun off the sensor: it is charge from
the source's own pixels.

A dome that has been wiped throws something no lens does: a fan of coloured
light across the frame. A cloth leaves swaths of fine grooves, a few
micrometres apart and nearly parallel along each stroke. One groove alone
is a slit: it spreads the light across itself to about `wavelength / width`
and colours it only weakly, red reaching a little further than blue. A
swath of them is a diffraction grating. It sends light off across the
grooves, each wavelength to its own angle,
`sin(theta) = m * wavelength / spacing`, so one stroke throws one ray
through the sun: a spectrum for every order `m`, blue end nearest the sun,
each twice as long as the last and half as bright, until they overlap into
pale pinks and greens and then white. The dome is far inside the lens's
focus, so a pixel gathers the light of the patch of dome it looks through,
and `theta` is the whole angle between the sun and the direction it looks
in: a dome faces the lens wherever the lens looks through it. (A flat
window's grooves obey `spacing * (sin(theta_m) - sin(theta_i)) = m *
wavelength` about its one normal, which near the sun is the same.) A sun
far off the axis therefore has its orders drawn out on the sensor as
everything out there is, and past a right angle from it the dome is in its
own shadow and there is no fan.

Strokes differ in direction, so the rays fan out, and they lie side by side
over the whole dome, so the fan is an even field of light and not bright
rays with dark between them. What varies over it is the colour. The strokes
of one cloth differ in spacing by a tenth or so, and one stroke as much
across its width, which from the second order on is half an order: each ray
is in its own colours beside the next, in patches a few degrees long. With
every stroke's grooves the same distance apart the colours would lie in
arcs round the sun, and a wiped window in the sun shows none (a frame from
a camera with the low sun on its window, measured: the light across the fan
even to a few code values, the colour varying by more, in patches about
three degrees long and one and a half wide, and about a fifth of that
variation left after averaging across eight degrees of the fan). The
spacing is the parameter, in micrometres, and the field of view turns the
angles into pixels: at 2.5 um green of the first order is 12 degrees off
the sun, at 10 um three. That frame fixes the product of the two and not
either: its colours are those of the second to the fifth order, which is
grooves 3 to 5 um apart if the sun is some 25 degrees past the frame's
edge, where the directions of its rays put it, and 10 um if it is 8. The
colours are a sensor's
and not an eye's: three filters about 90 nm wide and a red that ends at the
infrared-cut filter still tell the fourth and fifth orders apart, where the
eye's wider ones have added them up to a pale tint (at a path difference of
2 to 2.6 um the three channels differ by half on a sensor and by a quarter
to the eye). Past the sixth order both see nearly white, so the colour
reaches as far from the sun as the grooves are fine. How far the light
itself reaches is the width of a groove, the slit's own spread; the grooves
of a stroke are not all one width, so its dark places are filled in and the
fan dims and reddens towards them. The fan needs no sun in the picture,
since the dome is lit from well outside the lens's view, and its strength
is the level of its bright rays where it is in the frame, not of its one
brightest peak. It is drawn once as a strip of direction by the sine of
the angle off the sun, in which the orders are evenly spaced, and read back
at every pixel.

Dust on the dome is the other thing the sun finds. It is the second term
of the image a dirty lens forms, `I = I0 (a * k) + Ia * k` (Gu et al.
2009): what the layer gathers from light outside the picture and sends in,
blurred by the lens's defocus of a layer that close. Under a grey sky the
light gathered is the whole sky's, and that is `DirtSoil`. Under the sun it
comes from one direction, and a grain large against the wavelength
scatters mostly forwards, into a lobe about `wavelength / diameter` wide,
so the veil is brightest where the frame looks nearest the sun and falls
off round it, without any of the frame being free of it. Most dust is too
fine to show singly and is drawn as that even veil. The coarse grains,
whose sizes follow the distribution cleanliness is specified with
(IEST-STD-CC1246), are each the aperture's disc, `aperture / distance`
across: wide and soft behind an open iris, a speckle behind one stopped
down for the daylight. Their share of the light goes by their number, and
no one disc is let outshine the veil. Both are added light, as the fan is,
so the veil takes contrast from the fan and none of its colour. For a sun
out of the frame this veil is all the haze there is: the lens's own veiling
glare, light scattered in the barrel and returned between its surfaces,
is drawn round the source and has fallen to a few thousandths of full scale
by the frame's edge, and the ghosts are separate patches. One frame cannot
tell the dust's haze from the barrel's, which have the same shape, bright
towards the sun with a floor everywhere, so one term draws both.

The sun's glints are the last thing it leaves in such a frame. Chrome, a
mirror or a wet windscreen shows the sun as a point, a small image of it
far over the exposure, and the lens spreads each as it spreads the sun
itself: in daylight the iris is stopped well down, and every straight edge
of it throws a spike of diffracted light across itself. There is one iris,
so every glint has the same spikes at the same angles, four from an iris of
four edges, and that sameness is what tells them from anything on the
glinting surface. They are found in the frame itself, as its small patches
clipped to white; larger clipped areas are sky or a sunlit wall and are
left alone. White text burned into a frame is clipped and small too, so the
flare belongs before the overlay, as the lens is.

---

## 6. Sensor, ISP and transmission

Most of what degrades a CCTV feed is not weather.

```mermaid
flowchart LR
    SCENE["scene"] --> ATM["atmosphere"]
    ATM --> OPT["optics"]
    OPT --> SENS["sensor"]
    SENS --> ISP["ISP"]
    ISP --> CODEC["codec"]
    SCENE -.-> S0["MountShift: where the camera points, before anything is in front of it"]
    SENS -.-> S1["NightIrMode, IrCutFilterFault, NightRain, NightSnow, NightInsects, SpiderWeb, IrDomeGlare, AcFlicker, RollingShutter, CameraVibration, SubjectMotion, SensorNoise, DemosaicArtifacts"]
    ISP -.-> S2["ExposureTransient, WdrToneMapping, TemporalDenoiseArtifacts, EdgeEnhancement, OnScreenOverlay drawn by the camera"]
    CODEC -.-> S3["VideoCodecArtifacts or AnalogVideoArtifacts, TransmissionFaults, OnScreenOverlay drawn by the recorder"]
```

`physical_order()` sorts a list of transforms into this chain. Out of order
produces images that could not exist: codec blocking underneath lens blur
means the lens blurred an already-compressed image.

### AC flicker — why the band *count* is the whole story

```mermaid
flowchart TD
    MAINS["mains 50/60 Hz"] --> F["flicker = 2x mains, 100/120 Hz"]
    LAMP["lamp waveform, abs sin to the power n"] --> HARM["Fourier harmonics"]
    F --> NULL["exposure T"]
    NULL --> SINC["each harmonic times sinc of n T f"]
    HARM --> SINC
    F --> BANDS["bands = f x readout"]
    READ["readout 20-60 ms"] --> BANDS
    SINC --> PROF["row gain profile"]
    BANDS --> PROF
    PROF --> OUT["multiply radiance, in linear light"]
```

Three things this gets right that a hand-drawn band pattern would not.

**Cancellation is exact.** An exposure spanning a whole flicker period
averages the oscillation away — the physical basis of a camera's anti-flicker
setting — so the effect must *vanish*, not merely weaken. Each harmonic
carries its own `sinc(n T f)`, so when `T f` is a whole number so is every
multiple, and the entire profile goes together.

**The lamp is not a sinusoid.** Only an incandescent filament is, because its
thermal mass low-passes the supply. A discharge lamp follows `|sin|`; a cheap
LED driver conducts in narrow pulses near the mains peaks. The exponent spans
them, and the harmonics are what give bands visible edges.

**Band count decides legibility.** Two broad bands is a smooth luminance
gradient, and the eye discounts those as an exposure difference however deep
they are. Readout time therefore matters more than depth: a rolling shutter
reads out over roughly its frame period, so 25-30 fps gives 33-40 ms and a
bandwidth-limited 17 fps stream gives 60 ms, for 2-7 bands rather than 1-3.

### Sensor noise: counted in electrons, drawn on the mosaic

Shot noise is the square root of the electrons a pixel collected; read noise
is a few electrons whatever it collected. Gain creates neither. It decides
how few electrons count as full scale, so `gain_range_db` is the knob:
`electrons = image x full_well / gain`.

The noise is drawn per site of the Bayer mosaic and then demosaiced with the
picture's own interpolation. One sample in four is red and one in four blue,
so their noise comes out spread over more pixels than green's: the coarse,
coloured blotching of a real low-light frame, which independent per-channel
noise does not have. It runs before the ISP, which is what gives
`TemporalDenoiseArtifacts` something to remove.

### Night fog and glare: what the lights in the frame do

At night the fog is not lit by a sky, so its veil is not even. `NightFog`
dims everything by `exp(-beta z)` as by day and fades it towards the fog's
own brightness, which it reads off the frame: the light the surfaces in a
region send back, divided by a typical albedo, is the light that fell
there, and fog under it is `0.4` of a white surface. Blurred over a tenth
of the diagonal, that is a veil bright and lamp-coloured near the lamps and
dark between and above them. Each lamp also gets a halo: droplets scatter
forward, so 60% of what leaves its beam arrives from just beside it, wider
the more fog is in front. (The first version had the halo and no veil, and
made its halo by blurring everything the fog removed. That is a dim frame
plus a blurred copy, and it looked blurred, not foggy.) Under the infrared
ring it adds the camera's own
backscatter — an even wall across the beam, because the lamp's `1/z^2` and
the lit volume's `z^2` cancel — and attenuates the scene twice.

`SourceGlare` is `SunFlare`'s optics on each compact clipped region of the
frame (`utils/sources.py`): glare, starburst and ghosts per lamp. Both
transforms treat a clipped pixel as several times full scale, since a lamp's
recorded value is a lower bound; that factor is a parameter, not a
measurement. Large clipped areas — a blown sky, a sunlit wall — are not
lights and are left alone.

### Packet loss: done to the bitstream, not drawn

`TransmissionFaults` encodes a clip of two to six frames with x264, cuts
the slices into 1200-byte packets, loses some in bursts, and has ffmpeg
decode the rest. A slice that lost its first packet is gone; one that lost
a later packet is either cut off there or passed on with the gap closed,
and the second is where blocks of garbage come from. The decoder either
conceals a missing region from the previous picture or leaves it as zeroed
memory, which is green. Damage is then where a decoder puts it: from a
macroblock to the end of its slice, and carried into every later frame of
the group.

A still image has no previous picture to conceal from, so the clip is the
image sliding into place from `scene_motion_range` away, with the last
frame where it was given. On an unmoving scene concealed loss is nearly
invisible, which is true of real streams. Moving objects are not modelled:
nothing puts a car where it was two seconds ago.

### Night rain: the same drop, lit by the camera

```mermaid
flowchart TD
    RATE["rain rate"] --> POP["drops in the beam"]
    LAMP["illuminator"] --> IRR["irradiance falls as inverse square"]
    IRR --> BRIGHT["drop radiance: near saturates, far vanishes"]
    POP --> STREAK["streak, alpha = w squared over L, as in daylight"]
    BRIGHT --> STREAK
    STREAK --> ADD["added, not composited over"]
    IRR --> BACK["backscatter from the unresolved drops"]
    BACK --> ADD
    ADD --> OUT["frame"]
```

A daylight streak takes the sky's radiance, so it lifts the pixels it crosses
by about 8 sRGB levels against 17 levels of asphalt texture — half a sigma
into the background, which is why `RandomRain` reads as haze rather than as
streaks. Nothing about the drop is wrong; its illumination is.

`NightRain` changes only that. The lamp lights the drop rather than the sky,
so brightness falls as inverse-square distance *from the camera*, and the
scene behind it is dark — both sides of the contrast move at once. It adds
rather than occludes, because a drop scattering the lamp's light back is not
hiding anything behind it. And it sorts **after** `NightIrMode`, because its
streaks are already in infrared terms.

See [`rain_visibility.md`](rain_visibility.md) for the measurements behind
all of that.

`NightSnow` is the same correction for snow, for a failure that is easier to
miss. `RandomSnow` placed before `NightIrMode` sends its flakes through the
infrared conversion with the rest of the frame, and that conversion lights
each pixel by the depth of the *scene* there. A flake half a metre from the
lens, drawn over a sky fifty metres away, is lit as though it were fifty
metres away. Measured over a dark sky, the share of pixels standing clear of
the background was 0.01-0.11% that way and 2.7-6.5% with the flakes lit by
their own distance from the lamp. So at night the snow is split: its veil and
whatever has settled stay with `RandomSnow`, before the conversion, and the
falling flakes come after it.

### A spider's web: light, never shadow

```mermaid
flowchart TD
    WEB["orb web: frame, radii, capture spiral, in a tilted plane"] --> PIECE["threads cut into pieces, each at its own distance z"]
    PIECE --> DISC["blur disc: radius = A f / 2z, the aperture seen from the thread"]
    PIECE --> LAMP["lamp: inverse square, dark in the last centimetres before the glass"]
    PIECE --> BEAD["beads of glue and dew: a share of the thread's light, as points"]
    DISC --> SUM["discs added, as light adds"]
    LAMP --> SUM
    BEAD --> SUM
    SUM --> GLARE["veiling glare, before clipping"]
    GLARE --> OUT["added to the frame"]
```

`SpiderWeb` is the third transform lit by the camera, and the arithmetic of
why is the same as for a raindrop, more extreme. A thread of silk is a few
micrometres across. Ten centimetres from a 4 mm lens it projects 0.04 px,
spread by defocus over a disc some 15 px wide: it covers a four-hundredth of
the pixels it touches. Under the sky that is a quarter of a percent of full
scale, and a web is invisible by day. Under a lamp 10 cm away, against a
scene the same lamp lights from 10 m, the thread receives ten thousand times
the scene's irradiance, and a four-hundredth of that is 25 times a white
wall. So the web only **adds** light; it is far too thin to hide anything.

Everything else follows from where each thread is. A point out of focus is
drawn as the aperture, a disc of radius `A f / 2z`, and brightness follows
the lamp, so the near side of a tilted web is bright and blurred wide and
the far side dim and fine. The beads of glue on the capture spiral, and of
dew on everything, are points, so each is one disc; whether they merge into
a band or stand apart as pearls is the ratio of their spacing to the
aperture's diameter, at any distance, because both project as `1/z`. The
lamp is a ring of LEDs around the lens, so its inverse square stops short of
the glass: a thread lying on the dome is beside every beam and dark.

A thread at the reference distance peaks at the gain it was given (within
4%, measured), beading moves a thread's light without adding any, and the
discs are summed, not maximised, so crossings and overlapping beads are
brighter, as in footage. The spider is the one thing here with a surface:
it hides what is behind it and returns the lamp's light from all of itself,
forty times a thread's band at the same distance, which no exposure holds.

It sorts **after** `NightIrMode`, with the night rain and snow and for
their reason. `HousingOccluders` still draws its own, simpler webs as
blurred lines; this is the web as geometry.

### Eighteen more, and the one idea behind each

Each of these is built the way the web is: from the one physical fact that
decides the picture, with the rest derived from it and the derivation
tested. The module docstrings carry the arithmetic; this is the index.

| Transform | The fact it is built on | What follows, and is tested |
| --- | --- | --- |
| `NightInsects` | An insect moves during a long exposure and returns a fixed amount of light in it | A streak as long as speed times shutter time over distance; the same light over a longer streak for a faster insect; one lobe a wing beat; brightness by its own distance from the lamp |
| `IrDomeGlare` | The dome mirrors the ring of LEDs that surrounds the lens | A ring, defocused to a band; an arc when the lens is tilted off the dome's axis; one lobe an LED; dirt moves the light and adds none |
| `FrostOnGlass` | Ice scatters and does not absorb, and grows as ferns | The scene behind is replaced by its own wide blur plus picked-up light, not darkened; fronds start at the cold rim, branch at sixty degrees and run ahead of the even layer, with clear glass between them |
| `SnowOnHousing` | A lump of snow is thick, on the housing, and lit through | It hides, with an edge that is a gradient; pale and a little blue by day, darker where it is thicker; clipped under the lamp |
| `LensTamper` | Whatever is on the lens is far out of focus | Speckle merges to haze and tape edges to gradients; tape and a cover pass light and no image, and beside them the scene is untouched |
| `FoliageIntrusion` | A branch has a distance, and every leaf its own turn | Distance sizes the leaves, sets their blur through the aperture, their smear in the wind over the exposure, and their brightness under the lamp; a leaf's turn foreshortens it and, under the lamp, dims it by as much |
| `FocusShift` | A displaced focal plane is a lens focused at some near distance `s` | Every point is the aperture's disc, `A f abs(1/s - 1/z)` across: far things blurred alike, whatever stands at `s` sharp |
| `IrCutFilterFault` | Past 800 nm all three colour filters are nearly clear | The infrared picture is added to every channel; exposure holds the level and white balance the average, and foliage, bright in the infrared, stays pale |
| `DemosaicArtifacts` | A sensor samples one colour a pixel | Detail as fine as the pixels comes out coloured, which colour depending on where the pattern falls; the lens's blur limits it |
| `CameraVibration` | The exposure adds up the picture over the camera's path | Smear proportional to shutter time until it holds the whole swing, piled up at the swing's ends; the frame displaced by the path's mean, annotations with it |
| `AnalogVideoArtifacts` | Brightness and colour share one one-dimensional signal | Detail is lost along the line only; encoding onto a subcarrier and decoding leaves cross-colour and dot crawl by itself; a reflection is a copy to the right |
| `OnScreenOverlay` | None: it is in the footage | Lettering in whole dots, legible and inside the frame at any size; a box under a privacy mask is dropped; where it sorts depends on who draws it |
| `GroundFog` | Fog on the ground is a layer, thinning exponentially with height | Optical depth is a closed-form integral along each ray, checked against the sum; a ray that dips into the layer meets more fog than a level one of the same length; the sky is clear overhead and closed at the horizon, which a tilt drawn for the frame is levelled to keep under the frame's sky |
| `LocalPlumes` | A plume is somewhere, and lit from above | Sized by metres at its distance; hides only what is behind it; widens and thins as it rises; brightest on top and greyer underneath |
| `EdgeEnhancement` | A camera sharpens by adding back the difference from a blur, on luma, after gamma | A bright line on the bright side of every edge and a dark one on the dark, as wide as the blur and as deep as the gain; grain under the coring threshold left alone and over it multiplied; the same step in every channel |
| `MountShift` | A camera turned about its own centre sees the same rays | The new picture is the old one under `K' R K^-1`, with no depth and no guess; two turns compose into one; the lens is lengthened as far as the turn needs for the view to stay inside the picture; masks, boxes and keypoints go where the picture goes. A camera moved is another picture, and is not attempted |
| `SubjectMotion` | A frame is a sum over time, and each stage of a camera sums differently | What moved is spread along its path by the shutter with its light kept, and leant by the rolling shutter; trailed by the noise filter only where the filter cannot tell it from noise; and by a staggered WDR pair shown where each capture found it, the long one up to where it clips, channel by channel, so that a dark thing over a bright ground leaves a grey ghost and a coloured one fringes. A vehicle goes along its road, or its own length where it is on none, the way its lamps say; how far in pixels is speed over distance through the lens. What stands nearer stays in front, and a noisy frame's grain is put back over the smear |
| `HeatShimmer` | Turbulence tilts and blurs by amounts the theory of seeing gives | Displacement as the square root of the path, blur only where the air is worse than the lens; over a street's length, nothing |

### Night IR

```mermaid
flowchart TD
    RGB["scene RGB"] --> NIR["NIR reflectance: red-weighted plus chlorophyll term"]
    DEPTH["depth z"] --> IRR["illuminator irradiance, inverse square"]
    IRR --> BEAM["times beam falloff"]
    NIR --> SIG["signal = reflectance x (irradiance + ambient)"]
    BEAM --> SIG
    SIG --> AE["auto-exposure: 80th percentile to target"]
    AE --> NOISE["plus shot noise and read noise, scaled by gain"]
    NOISE --> TINT["slight residual cast"]
```

Foliage goes **bright**, which a luma conversion gets backwards —
chlorophyll reflects strongly in the near infrared. Gain scales the noise but
not the signal: on a real camera gain is one of the levers the AE loop uses
to *reach* its target, not something applied on top of a level it already
hit. Applying it twice put a fifth of the frame against the clipping point by
construction.

Where the provider knows the scene's lamps the night is not lit evenly:
see [the road at night](road_surface.md#at-night).

### Night in colour

```mermaid
flowchart TD
    RGB["scene RGB: what each surface sends back"] --> EVEN["road without the day's light and shade"]
    PROV["provider: street lamps, vehicles, ground"] --> SPACE["lamps placed in space"]
    SPACE --> POOLS["street lamps: pools, inverse square, in the lamps' colour"]
    SPACE --> BEAMS["headlamps: two beams per lit vehicle"]
    GLOW["sky glow, everywhere"] --> SUM["light arriving, per channel"]
    POOLS --> SUM
    BEAMS --> SUM
    EVEN --> SIG["signal = surface x light"]
    SUM --> SIG
    SIG --> AE["auto-exposure, lit road held below white"]
    AE --> LAMPS["plus the lamps themselves and their bloom"]
    LAMPS --> NOISE["plus shot and read noise per channel"]
    SPACE -.-> AIR["the lamps' light on the air, noted for fog, rain and snow"]
```

`NightColorMode` is the night a colour camera sees. Its light has the
colour of its lamps, one kind to a street: sodium at 2100 K is orange with
almost no blue, an LED is white. The same lighting as the infrared night's,
from the same reading of the scene; without that reading it is lit by the
sky's glow alone.

---

## 7. Severity, composition, and what varies

```mermaid
flowchart LR
    SEV["SEVERITY 1 to 5"] --> KW["preset kwargs per transform"]
    KW --> T["transform"]
    T --> P{"p fires?"}
    P -->|no| PASS["image unchanged"]
    P -->|yes| DRAW["draw physical quantities from their ranges"]
    DRAW --> REND["render"]
```

One rule worth stating because breaking it caused two visible bugs:
**whether an effect applies is what `p` is for.** A count range starting at
zero, or an exposure range straddling the flicker null, means a caller who
set `p=1.0` — and so explicitly asked for the effect — gets a bit-identical
frame back a quarter of the time. Parameters decide how *strongly*, never
*whether*.

---

## 8. Auditing: the loop that keeps this honest

Almost nothing here is chosen directly, so an image cannot tell you whether a
derivation held — only whether the result looks plausible. A chain that
quietly breaks still produces a plausible picture, which is the failure mode
worth hunting.

```mermaid
flowchart LR
    T["transform"] -->|record_draw| LOG[("draws.jsonl")]
    T --> IMG["rendered frame"]
    LOG --> CHK["closed-form checks against the logged draws"]
    IMG --> EYE["look at it, full size, next to a clean frame"]
    CHK --> REV["physical_review.md"]
    EYE --> REV
```

`CameraTransform.__init_subclass__` instruments every subclass
automatically, so transforms do not opt in and recording costs one flag check
when off.

Both arms are load-bearing, and [`physical_review.md`](physical_review.md)
exists because each has caught things the other missed. The numeric checks
found a recorder whose schema changed with particle count; looking at frames
found two effects that rendered as nothing while every numeric check passed.
