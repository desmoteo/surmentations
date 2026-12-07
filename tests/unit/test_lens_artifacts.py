"""Lens dirt, sun flare and their kin: the output contract and each effect's physical signature."""

import math
from collections.abc import Callable

import cv2
import numpy as np
import pytest

from surmentations import mode
from surmentations.lens.dirt import DirtSoil
from surmentations.lens.sun_flare import (
    SunFlare,
    add_glint_starbursts,
    diffraction_starburst,
    dust_scatter,
    find_glints,
    wipe_fan_texture,
)
from surmentations.lens.water_droplets import (
    WaterDroplets,
    capillary_length_mm,
    power_law_radii,
)
from surmentations.utils.photometry import srgb_to_linear
from surmentations.utils.spectral import ghost_tint


@pytest.fixture
def image() -> np.ndarray:
    """A frame of uniform noise, as a fixture."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    "transform",
    [
        DirtSoil(p=1.0),
        WaterDroplets(p=1.0),
        SunFlare(p=1.0),
    ],
    ids=["dirt_soil", "water_droplets", "sun_flare"],
)
def test_output_shape_dtype_and_range(transform, image: np.ndarray) -> None:
    out = transform(image=image)["image"]
    assert out.shape == image.shape
    assert out.dtype == image.dtype
    assert out.min() >= 0
    assert out.max() <= 255


@pytest.mark.parametrize(
    "transform",
    [DirtSoil(p=1.0), WaterDroplets(p=1.0), SunFlare(p=1.0)],
    ids=["dirt_soil", "water_droplets", "sun_flare"],
)
def test_p_zero_is_identity(transform, image: np.ndarray) -> None:
    transform.p = 0.0
    out = transform(image=image)["image"]
    np.testing.assert_array_equal(out, image)


def test_dirt_mask_in_unit_range(image: np.ndarray) -> None:
    t = DirtSoil(p=1.0, smudge_count_range=(3, 6))
    for _ in range(20):
        out_params = t.get_params_dependent_on_data({"shape": image.shape}, {})
        mask = out_params["dirt_mask"]
        assert mask.shape == image.shape[:2]
        assert mask.min() >= 0.0
        assert mask.max() <= 1.0


def test_dirt_is_far_more_visible_against_a_bright_source(image: np.ndarray) -> None:
    """Grime scatters light rather than tinting it, so it should be close to
    invisible in flat light and obvious when something bright is in frame.

    Visibility is measured as the *spatial structure* the grime introduces
    (the standard deviation of the change), not the mean absolute change.
    The two stopped being interchangeable once deposits carried a real
    single-scattering albedo: an absorbing deposit such as soot also removes
    a few percent of the light uniformly, which shows up in a mean-absolute
    metric but is exactly the part a camera's auto-exposure cancels and is
    not what makes dirt conspicuous. What makes it conspicuous is a bright
    source being smeared across the mask, which is structure.
    """
    flat = np.full((128, 128, 3), 90, dtype=np.uint8)
    backlit = flat.copy()
    cv2.circle(backlit, (64, 30), 18, (255, 255, 255), -1)

    t = DirtSoil(p=1.0)
    t.set_random_seed(0)
    params = t.get_params_dependent_on_data({"shape": flat.shape}, {})

    flat_structure = (
        t.apply(flat, **params).astype(np.float32) - flat.astype(np.float32)
    ).std()
    backlit_structure = (
        t.apply(backlit, **params).astype(np.float32) - backlit.astype(np.float32)
    ).std()
    assert backlit_structure > flat_structure * 1.5


def test_dirt_deposits_absorb_in_albedo_order() -> None:
    """A deposit's single-scattering albedo is what it does *not* absorb, so
    dimming in flat light must follow 1 - albedo across the palette."""
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)

    def mean_shift(deposit: str) -> float:
        shifts = []
        for seed in range(6):
            t = DirtSoil(p=1.0, deposits=(deposit,))
            t.set_random_seed(seed)
            params = t.get_params_dependent_on_data({"shape": flat.shape}, {})
            out = t.apply(flat, **params).astype(np.float32)
            shifts.append(float((out - flat.astype(np.float32)).mean()))
        return float(np.mean(shifts))

    # Ordered by increasing absorption (decreasing albedo), so each must dim
    # the frame strictly more than the one before it.
    ladder = ["limescale", "mineral_dust", "road_film", "soot"]
    shifts = [mean_shift(name) for name in ladder]
    # Deliberately pairwise, so the shorter second argument is the point.
    assert all(a > b for a, b in zip(shifts, shifts[1:], strict=False)), shifts
    # A near-non-absorbing deposit must be close to invisible in flat light.
    assert shifts[0] > -1.5


def test_dirt_deposit_hue_matches_the_substance() -> None:
    """Mineral dust absorbs toward the blue and so must leave a warmer cast
    than soot, which absorbs almost flat across the visible band."""
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)

    def warmth(deposit: str) -> float:
        values = []
        for seed in range(6):
            t = DirtSoil(p=1.0, deposits=(deposit,), coverage_range=(0.3, 0.3))
            t.set_random_seed(seed)
            params = t.get_params_dependent_on_data({"shape": flat.shape}, {})
            out = t.apply(flat, **params).astype(np.float32).reshape(-1, 3).mean(axis=0)
            values.append(float(out[0] - out[2]))
        return float(np.mean(values))

    assert warmth("mineral_dust") > warmth("soot") + 1.0
    assert abs(warmth("soot")) < 1.0


def test_dirt_glows_under_a_sky_the_camera_cannot_see() -> None:
    """Dirt scatters light in from the whole hemisphere in front of the glass,
    and most of that is outside the frame. A camera looking down at a road
    has grime lit by a sky several times brighter than its view, which is the
    milky lift a dirty dome shows by day — and what the model lacked while it
    scattered only the frame's own light: a patch over asphalt was replaced
    by a blur of the same asphalt, and the effect was all but invisible.

    With the surroundings no brighter than the frame, flat light still shows
    nothing: there is no brighter light to bring in.
    """
    road = np.full((128, 128, 3), 70, dtype=np.uint8)

    def render(ambient: float) -> tuple[np.ndarray, np.ndarray]:
        t = DirtSoil(
            p=1.0,
            deposits=("limescale",),
            ambient_light_range=(ambient, ambient),
            dust_film_range=(0.0, 0.0),
            absorption_range=(0.0, 0.0),
        )
        t.set_random_seed(4)
        params = t.get_params_dependent_on_data({"shape": road.shape}, {})
        return t.apply(road, **params).astype(np.float32), params["dirt_mask"]

    level, _mask = render(1.0)
    assert float(np.abs(level - 70.0).max()) < 4.0, "flat light, nothing brighter to scatter in"

    lit, mask = render(4.0)
    thick, clean = mask > 0.5, mask < 0.02
    assert thick.any() and clean.any()
    assert float(lit[thick].mean()) > 70.0 + 5.0, "grime under an open sky should lift the road"
    assert float(np.abs(lit[clean] - 70.0).max()) < 2.0, "clean glass must stay clean"
    # Bounded by what is there to scatter: it cannot outshine the sky it
    # stands in for (four times the frame, here level 133).
    assert float(lit.max()) < 133.0


def test_a_dust_film_leaves_no_clean_glass() -> None:
    """Patches are what splashed or was smeared; the film is what settled.
    It is even, so it veils every pixel and lowers contrast everywhere."""
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[:, 64:] = 200

    def render(film: float) -> tuple[np.ndarray, np.ndarray]:
        t = DirtSoil(p=1.0, dust_film_range=(film, film), ambient_light_range=(1.0, 1.0))
        t.set_random_seed(2)
        params = t.get_params_dependent_on_data({"shape": image.shape}, {})
        return t.apply(image, **params).astype(np.float32), params["dirt_mask"]

    _bare, bare_mask = render(0.0)
    filmed, filmed_mask = render(0.3)
    assert float(bare_mask.min()) < 0.01
    assert float(filmed_mask.min()) >= 0.3 - 1e-6
    assert float(filmed_mask.max()) <= 1.0
    # The dark half is lifted by light from the bright half, everywhere.
    assert float(filmed[:, :40].min()) > 3.0


def test_dirt_rejects_unknown_deposit() -> None:
    with pytest.raises(ValueError, match="Unknown deposit"):
        DirtSoil(p=1.0, deposits=("unobtanium",))


def test_water_droplets_refraction_stays_in_bounds(image: np.ndarray) -> None:
    # A steep drop bends rays by up to 41 degrees, which from near the edge
    # of the frame points well outside it. The remap reflects at the border,
    # so that must neither raise nor leave a hole.
    t = WaterDroplets(
        p=1.0,
        droplet_count_range=(20, 20),
        droplet_radius_range=(0.01, 0.12),
        cap_height_ratio_range=(0.9, 1.0),
    )
    out = t(image=image)["image"]
    assert out.shape == image.shape


def test_water_droplets_never_overlap(image: np.ndarray) -> None:
    """Separate drops stay separate: two that touched would have become one.

    Merged drops do exist — a share of them are caught mid-coalescence — but
    each is one entry here with extra lobes of the same water surface, so
    this still holds for everything listed. `test_water_on_glass.py` checks
    that the lobes join and that drops this far apart do not."""
    t = WaterDroplets(
        p=1.0,
        droplet_count_range=(40, 40),
        droplet_radius_range=(0.006, 0.02),
        streak_length_range=(1.5, 4.0),
        # A wide pane means each pixel spans more millimetres, so a drop of a
        # given pixel size is physically larger and more of them pass the
        # shedding threshold — which is what puts elongated runners in the
        # field, so the non-overlap rule is exercised on those too.
        pane_width_range_mm=(300.0, 300.0),
    )
    for seed in range(10):
        t.set_random_seed(seed)
        params = t.get_params_dependent_on_data({"shape": image.shape}, {})
        droplets = params["droplets"]
        for i in range(len(droplets)):
            cx1, cy1, r1, _cap1, s1, *_rest1 = droplets[i]
            footprint1 = r1 * max(1.0, s1)
            for j in range(i + 1, len(droplets)):
                cx2, cy2, r2, _cap2, s2, *_rest2 = droplets[j]
                footprint2 = r2 * max(1.0, s2)
                dist = math.hypot(cx1 - cx2, cy1 - cy2)
                assert dist >= footprint1 + footprint2 - 1e-6, (
                    f"seed {seed}: droplets {i} and {j} overlap "
                    f"(dist={dist:.2f}, footprints={footprint1:.2f}+{footprint2:.2f})"
                )


def test_water_droplets_degrade_gracefully_when_canvas_too_small() -> None:
    """Requesting more droplets than can fit without overlap should place
    fewer, not raise or hang."""
    t = WaterDroplets(p=1.0, droplet_count_range=(60, 60), droplet_radius_range=(0.2, 0.25))
    small_image = np.zeros((100, 100, 3), dtype=np.uint8)
    params = t.get_params_dependent_on_data({"shape": small_image.shape}, {})
    assert 0 < len(params["droplets"]) < 60


def test_sun_flare_ghosts_lie_on_source_center_line(image: np.ndarray) -> None:
    t = SunFlare(p=1.0, flare_position=(0.9, 0.1), ghost_count_range=(5, 5))
    params = t.get_params_dependent_on_data({"shape": image.shape}, {})
    source = np.array(params["source"])
    center = np.array(params["center"])
    direction = center - source
    direction /= np.linalg.norm(direction)

    for gx, gy, *_optics in params["ghosts"]:
        ghost = np.array([gx, gy])
        to_ghost = ghost - source
        # Cross product magnitude ~0 => collinear with the source-center line.
        cross = direction[0] * to_ghost[1] - direction[1] * to_ghost[0]
        assert abs(cross) < 1e-3


def test_sun_flare_intensity_is_monotonic(image: np.ndarray) -> None:
    dim_image = SunFlare(p=1.0, flare_position=(0.5, 0.5), intensity_range=(0.2, 0.2))(
        image=image
    )["image"]
    bright_image = SunFlare(p=1.0, flare_position=(0.5, 0.5), intensity_range=(2.0, 2.0))(
        image=image
    )["image"]
    assert bright_image.astype(np.float32).mean() >= dim_image.astype(np.float32).mean()


def test_condensation_stain_edges_are_soft_but_wipe_edges_are_sharp() -> None:
    """Two different physical boundaries, two different edge profiles.

    A stain's border is a nucleation gradient — droplet density thins out
    until the glass reads clear — so it must fade over a wide band. A wiped
    track is the opposite: a sliding drop picks the film up mechanically, so
    its contact line leaves a crisp boundary. Getting these the wrong way
    round (soft wipes, hard stains) is what makes condensation read as
    pasted-on blobs.
    """
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    t = WaterDroplets(
        p=1.0,
        droplet_count_range=(18, 18),
        condensation_coverage_range=(0.6, 0.6),
        trail_probability=1.0,
        trail_length_range=(0.4, 0.6),
        # Only drops past the shedding threshold leave a wiped track, so the
        # pane has to be wide enough that some of them do — otherwise there
        # are no wipe edges for this test to measure at all.
        pane_width_range_mm=(120.0, 120.0),
    )
    t.set_random_seed(3)
    field = t.get_params_dependent_on_data({"shape": image.shape}, {})["condensation"]

    gradient = np.abs(cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3))
    # Wipe tracks are vertical strokes, so they are the only source of steep
    # horizontal gradients; stain borders contribute the shallow ones.
    steep = np.percentile(gradient[gradient > 1e-4], 99.5)
    typical = np.percentile(gradient[gradient > 1e-4], 50)
    assert steep > 8.0 * typical, (
        f"wipe edges ({steep:.3f}) should be far sharper than stain borders ({typical:.3f})"
    )


def test_flare_ghost_tints_stay_in_the_coating_palette() -> None:
    """Ghost colour comes from thin-film interference in the lens coatings,
    not from a random hue rotation. A single-layer coating's residual
    reflectance always suppresses the middle of the band relative to at least
    one end, so ghosts land in the violet/amber/cyan family — green-dominant
    ghosts are the one thing the physics cannot produce."""
    for design_a in (460.0, 520.0, 550.0, 620.0):
        for design_b in (460.0, 520.0, 550.0, 620.0):
            tint = ghost_tint(design_a, design_b, incidence_deg=20.0, bounces=4)
            assert tint.max() == pytest.approx(1.0)
            assert tint.min() >= 0.0
            # Green is never strictly the brightest channel on its own.
            assert tint[1] <= max(tint[0], tint[2]) + 1e-6


def test_flare_higher_order_ghosts_are_more_saturated() -> None:
    """Each extra pair of internal bounces multiplies in another copy of the
    coating's residual spectrum, so high-order ghosts are more saturated —
    and correspondingly fainter, which the renderer pairs them with."""

    def saturation(bounces: int) -> float:
        tint = ghost_tint(480.0, 600.0, incidence_deg=20.0, bounces=bounces)
        return float(tint.max() - tint.min())

    assert saturation(6) > saturation(4) > saturation(2)


def test_starburst_spike_count_follows_blade_parity() -> None:
    """The starburst is the aperture's Fraunhofer diffraction pattern, so an
    even blade count gives N spikes (opposite edges are parallel and their
    spikes coincide) and an odd count gives 2N."""

    def spike_count(blades: int) -> int:
        pattern = diffraction_starburst(blades)
        size = pattern.shape[0]
        centre = size / 2.0
        angles = np.linspace(0.0, 2 * np.pi, 1440, endpoint=False)

        # Average over a radial *band*, not a single ring. Each spike carries
        # its own fringe structure and so passes through zeros along its
        # length; sampling one radius lands in those nulls and splits or drops
        # spikes, which is a property of the sampling, not of the pattern.
        profile = np.zeros_like(angles)
        for radius in np.linspace(size * 0.20, size * 0.40, 40):
            xs = np.clip((centre + radius * np.cos(angles)).astype(int), 0, size - 1)
            ys = np.clip((centre + radius * np.sin(angles)).astype(int), 0, size - 1)
            profile += pattern[ys, xs]

        above = profile > profile.mean() + 1.5 * profile.std()
        # Count contiguous runs around the (circular) profile.
        return int(np.sum(above & ~np.roll(above, 1)))

    # Even blade counts give N spikes because opposite edges are parallel;
    # odd counts give 2N.
    assert spike_count(6) == 6
    assert spike_count(8) == 8
    assert spike_count(5) == 10
    assert spike_count(7) == 14


def test_capillary_length_matches_water() -> None:
    """The shedding threshold is built on water's capillary length, which is
    a measured constant (~2.7 mm), not a tuning parameter."""
    assert capillary_length_mm() == pytest.approx(2.7, abs=0.05)


def test_droplet_sizes_follow_a_power_law() -> None:
    """Dropwise condensation reaches a self-similar regime with N(r) ~ r^-2,
    which is far heavier-tailed than a reshaped uniform: most of the glass
    carries fine spatter and only a few beads are large."""
    rng = np.random.default_rng(0)
    radii = power_law_radii(rng, 40000, 2.0, 40.0, tau=2.0)

    assert radii.min() >= 2.0
    assert radii.max() <= 40.0
    # A true r^-2 law puts the median near the small end, nothing like the
    # midpoint a uniform draw would give.
    assert np.median(radii) < 6.0
    # Counts in successive octaves must fall roughly like r^-2 integrated,
    # i.e. each octave up holds about half the previous one's population.
    low = ((radii >= 4) & (radii < 8)).sum()
    high = ((radii >= 8) & (radii < 16)).sum()
    assert 1.6 < low / max(high, 1) < 2.6


def test_only_large_droplets_slide() -> None:
    """Sliding is not a coin flip: a drop runs once gravity beats contact-line
    pinning, which happens above a size set by the capillary length. So every
    elongated drop must be larger than every round one is required to be."""
    t = WaterDroplets(
        p=1.0,
        droplet_count_range=(300, 300),
        droplet_radius_range=(0.002, 0.04),
        pane_width_range_mm=(30.0, 30.0),
    )
    t.set_random_seed(0)
    params = t.get_params_dependent_on_data({"shape": (512, 512, 3)}, {})

    radii = np.array([d[2] for d in params["droplets"]])
    stretch = np.array([d[4] for d in params["droplets"]])
    sliding = stretch > 1.6

    assert sliding.any(), "no droplet passed the shedding threshold"
    assert not sliding.all(), "every droplet slid; threshold is not discriminating"
    # The smallest runner must still be bigger than the median bead.
    assert radii[sliding].min() > np.median(radii[~sliding])


def test_stickier_glass_pins_more_droplets() -> None:
    """Higher contact-angle hysteresis is a stickier surface, so it holds
    larger drops in place and fewer of them run."""

    def sliding_fraction(hysteresis: float) -> float:
        t = WaterDroplets(
            p=1.0,
            droplet_count_range=(300, 300),
            droplet_radius_range=(0.002, 0.04),
            pane_width_range_mm=(30.0, 30.0),
            contact_angle_hysteresis_range=(hysteresis, hysteresis),
        )
        t.set_random_seed(0)
        params = t.get_params_dependent_on_data({"shape": (512, 512, 3)}, {})
        stretch = np.array([d[4] for d in params["droplets"]])
        return float((stretch > 1.6).mean())

    assert sliding_fraction(0.1) > sliding_fraction(1.0)


def test_ccd_smear_is_a_full_height_column_not_a_glow() -> None:
    """CCD smear is a charge-transfer effect, not an optical one.

    Charge leaks into the vertical shift register *while* the frame is being
    shifted out, so it is dragged uniformly down the whole column. That gives
    two properties no glow has, and both are the point of the artefact: it
    reaches the top and bottom edges of the frame, and it does **not** fade
    with distance from the light.
    """
    dark = np.full((300, 400, 3), 10, dtype=np.uint8)
    off = dict(
        streak_probability=0.0,
        ghost_count_range=(0, 0),
        dispersion_ring_probability=0.0,
        scratch_count_range=(0, 0),
        ir_leak_probability=0.0,
        window_ghost_probability=0.0,
        wipe_fan_probability=0.0,
        dust_scatter_probability=0.0,
        halo_radius_range=(0.95, 0.95),
        intensity_range=(1.0, 1.0),
    )
    source_y = 0.25

    t = SunFlare(
        p=1.0,
        flare_position=(0.5, source_y),
        sensor_smear_probability=1.0,
        sensor_smear_strength_range=(0.35, 0.35),
        sensor_smear_width_range=(4.0, 4.0),
        **off,
    )
    t.set_random_seed(0)
    smeared = t(image=dark)["image"].astype(np.float32)

    baseline = SunFlare(p=1.0, flare_position=(0.5, source_y), sensor_smear_probability=0.0, **off)
    baseline.set_random_seed(0)
    plain = baseline(image=dark)["image"].astype(np.float32)

    column = (smeared - plain).mean(axis=2)[:, 200]

    # Reaches both edges of the frame.
    assert column[0] > 3.0, column[0]
    assert column[-1] > 3.0, column[-1]
    # And is near-uniform down it: a glow centred on the source would be far
    # brighter at the source row than at the far edge.
    near_source = column[int(300 * source_y)]
    far_edge = column[-1]
    assert near_source == pytest.approx(far_edge, rel=0.25)


def test_a_random_off_frame_sun_sits_past_the_top_or_a_side_edge() -> None:
    """A road camera looks down, so a sun out of frame is above it or beside
    its upper half, and no further past the edge than the reach drawn."""
    height, width = 240, 320
    half_diag = math.hypot(width, height) / 2.0
    t = SunFlare(p=1.0, off_frame_probability=1.0, off_frame_reach_range=(0.05, 0.4))
    above = beside = 0
    for seed in range(60):
        t.set_random_seed(seed)
        x, y = t.get_params_dependent_on_data({"shape": (height, width, 3)}, {})["source"]
        assert not (0.0 <= x < width and 0.0 <= y < height)
        assert y <= height / 2.0 + 1e-6
        past = math.hypot(max(0.0, -x, x - width), max(0.0, -y, y - height))
        assert 0.0 < past <= 0.4 * half_diag + 1e-6
        above += y < 0.0
        beside += not 0.0 <= x < width
    assert above > 20 and beside > 10, (above, beside)


def test_a_sun_off_the_sensor_has_no_smear() -> None:
    """Smear is charge from the source's own saturated pixels, so a sun the
    sensor does not image draws no column, even with its x inside the frame."""
    for position, smeared in (((0.5, 0.25), True), ((0.5, -0.2), False), ((1.2, 0.3), False)):
        t = SunFlare(p=1.0, flare_position=position, sensor_smear_probability=1.0)
        t.set_random_seed(0)
        params = t.get_params_dependent_on_data({"shape": (240, 320, 3)}, {})
        assert (params["smear_strength"] > 0.0) == smeared, position


def test_ghosts_of_a_sun_outside_the_frame_show() -> None:
    """With the sun out of frame its ghosts are the whole flare. Drawn on the
    sRGB-encoded canvas they were decoded to a level or two of light; in
    linear light a ghost is as bright as its own strength makes it."""
    grey = np.full((240, 320, 3), 85, dtype=np.uint8)
    ghosts_only = dict(
        flare_position=(1.15, -0.3),
        streak_probability=0.0,
        dispersion_ring_probability=0.0,
        scratch_count_range=(0, 0),
        ir_leak_probability=0.0,
        window_ghost_probability=0.0,
        wipe_fan_probability=0.0,
        dust_scatter_probability=0.0,
        intensity_range=(1.0, 1.0),
        ghost_strength_range=(0.3, 0.3),
    )
    lifted = []
    for seed in range(8):
        frames = []
        for count in ((6, 6), (0, 0)):
            t = SunFlare(p=1.0, ghost_count_range=count, **ghosts_only)
            t.set_random_seed(seed)
            frames.append(t(image=grey)["image"].astype(np.int16))
        lifted.append(int((frames[0] - frames[1]).max()))
    assert min(lifted) >= 15, lifted


@pytest.mark.parametrize(
    ("edge_gain", "elongation"),
    [(0.1, 1.0), (2.5, 1.0), (0.1, 1.4)],
    ids=["filled", "ring", "stretched"],
)
def test_a_ghost_adds_the_same_light_whatever_its_shape(
    edge_gain: float, elongation: float
) -> None:
    """A ghost carries a fixed amount of light: its level over its polygon.
    A ring gathers it at the rim and a stretched ghost spreads it along its
    length, but neither adds or loses any."""
    from surmentations.lens.sun_flare import _SUNLIGHT_LINEAR, _add_ghosts, polygon_area

    canvas = np.zeros((400, 400, 3))
    size, strength, half_diag = 0.05, 0.5, 500.0
    ghost = (200.0, 200.0, size, 520.0, 560.0, 2, 10.0, edge_gain, 0.0, elongation, strength)
    _add_ghosts(canvas, [ghost], 1.0, 6, 0.0, 0.0, 0.0, 0.0, 0.0, half_diag)

    size_px = round(size * half_diag * 2)
    level = strength * (0.04 / size) ** 2
    expected = (
        polygon_area(6) * (size_px / 2) ** 2 * level * _SUNLIGHT_LINEAR
        * ghost_tint(520.0, 560.0, 10.0, 2)
    )
    np.testing.assert_allclose(canvas.sum(axis=(0, 1)), expected, rtol=1e-4)


def test_ir_leak_blooms_magenta() -> None:
    """Silicon stays sensitive past 700 nm, where all three Bayer dyes leak but
    green leaks least — so IR bloom reads magenta-red, never green."""
    dark = np.full((240, 320, 3), 12, dtype=np.uint8)
    off = dict(
        streak_probability=0.0,
        ghost_count_range=(0, 0),
        dispersion_ring_probability=0.0,
        scratch_count_range=(0, 0),
        sensor_smear_probability=0.0,
        window_ghost_probability=0.0,
        wipe_fan_probability=0.0,
        dust_scatter_probability=0.0,
        halo_radius_range=(0.95, 0.95),
        intensity_range=(1.0, 1.0),
    )
    t = SunFlare(
        p=1.0,
        flare_position=(0.5, 0.5),
        ir_leak_probability=1.0,
        ir_leak_strength_range=(0.5, 0.5),
        **off,
    )
    t.set_random_seed(0)
    leaked = t(image=dark)["image"].astype(np.float32)

    baseline = SunFlare(p=1.0, flare_position=(0.5, 0.5), ir_leak_probability=0.0, **off)
    baseline.set_random_seed(0)
    plain = baseline(image=dark)["image"].astype(np.float32)

    added = (leaked - plain).reshape(-1, 3).mean(axis=0)
    red, green, blue = added
    assert red > green and blue > green, added
    assert red > blue, added


def test_scratch_count_controls_streak_count() -> None:
    """Dome scratches are independent scatterers, so asking for more of them
    must put more light on the frame — unlike the iris starburst, whose spike
    count is fixed by the blade geometry and cannot be varied this way."""
    dark = np.full((240, 320, 3), 12, dtype=np.uint8)
    off = dict(
        streak_probability=0.0,
        ghost_count_range=(0, 0),
        dispersion_ring_probability=0.0,
        sensor_smear_probability=0.0,
        ir_leak_probability=0.0,
        window_ghost_probability=0.0,
        wipe_fan_probability=0.0,
        dust_scatter_probability=0.0,
        halo_radius_range=(0.95, 0.95),
        intensity_range=(1.0, 1.0),
    )

    def scattered_light(count: int) -> float:
        t = SunFlare(
            p=1.0,
            flare_position=(0.5, 0.45),
            scratch_count_range=(count, count),
            scratch_strength_range=(0.3, 0.3),
            **off,
        )
        t.set_random_seed(1)
        return float(t(image=dark)["image"].astype(np.float32).mean())

    assert scattered_light(0) < scattered_light(3) < scattered_light(9)


# -- The fan a wiped dome throws ---------------------------------------------

# A flare that is its fan and nothing else, on a frame with no light of its own.
_FAN_ONLY = dict(
    streak_probability=0.0,
    ghost_count_range=(0, 0),
    dispersion_ring_probability=0.0,
    sensor_smear_probability=0.0,
    ir_leak_probability=0.0,
    window_ghost_probability=0.0,
    scratch_count_range=(0, 0),
    dust_scatter_probability=0.0,
    wipe_fan_probability=1.0,
    intensity_range=(1.0, 1.0),
)


def _one_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every stroke's grooves exactly the spacing asked for, all along its ray."""
    from surmentations.lens import sun_flare

    monkeypatch.setattr(sun_flare, "_FAN_SPACING_DRIFT", 0.0)
    monkeypatch.setattr(sun_flare, "_FAN_SPACING_SCATTER", 0.0)
    monkeypatch.setattr(sun_flare, "_FAN_SPACING_WANDER", 0.0)


def _fan_light(position: tuple[float, float], seed: int = 0, **kwargs: object) -> np.ndarray:
    """What a fan adds to a black frame, in linear light, less the glare drawn without it."""
    black = np.zeros((240, 320, 3), dtype=np.uint8)
    frames = []
    for probability in (1.0, 0.0):
        settings = {**_FAN_ONLY, **kwargs, "wipe_fan_probability": probability}
        t = SunFlare(p=1.0, flare_position=position, **settings)
        t.set_random_seed(seed)
        frames.append(srgb_to_linear(t(image=black)["image"].astype(np.float32) / 255.0))
    return frames[0] - frames[1]


def test_a_gratings_first_order_puts_blue_nearest_the_source_and_red_furthest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grooves 0.9 um apart have one order, and it is a spectrum: each
    wavelength at ``sin(theta) = wavelength / spacing``, the sensor's green
    where its green filter peaks. A ray tinted one colour, or with red
    inside blue, is not diffraction."""
    _one_spacing(monkeypatch)
    strip, _ = wipe_fan_texture(3, 20.0, (0.9, 0.9), 0.9)
    ray = strip.sum(axis=0)
    sines = np.linspace(0.0, 0.9, ray.shape[0])
    # The light on the dome falls as the cosine of the angle: taken out, to
    # leave the spectrum.
    ray = ray / np.sqrt(1.0 - sines**2)[:, None]
    red, green, blue = (float(sines[int(np.argmax(ray[:, channel]))]) for channel in range(3))
    assert blue < green < red
    assert green == pytest.approx(0.535 / 0.9, abs=0.04)
    # Well inside the violet end of the first order, nothing but the white
    # streak of grooves in no order.
    inside = ray[sines < 0.22 / 0.9]
    assert float(np.ptp(inside / inside.sum(axis=1, keepdims=True), axis=0).max()) < 0.02


def test_coarse_grooves_repeat_their_spectrum_and_pale_where_orders_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 5 um the orders are a ninth of a radian apart, so a ray shows green
    several times over and, further out where they overlap, less colour than
    in its first order. One spectrum stretched over the frame would be a
    grating five times finer."""
    _one_spacing(monkeypatch)
    # Grooves narrow enough to light every order here alike: a wider one's
    # own dark place, where the fan dims and reddens, is another matter.
    monkeypatch.setattr("surmentations.lens.sun_flare._FAN_GROOVE_DUTY", (0.03, 0.03))
    strip, _ = wipe_fan_texture(5, 20.0, (5.0, 5.0), 0.8)
    ray = strip.sum(axis=0)
    sines = np.linspace(0.0, 0.8, ray.shape[0])
    purity = np.ptp(ray, axis=1) / np.maximum(ray.max(axis=1), 1e-9)
    first = purity[(sines > 0.08) & (sines < 0.14)].max()
    far = purity[sines > 0.6].max()
    assert first > 0.5 and far < 0.7 * first
    greenness = ray[:, 1] - 0.5 * (ray[:, 0] + ray[:, 2])
    inner = greenness[sines < 0.4]
    peaks = int(np.sum((inner[1:-1] > inner[:-2]) & (inner[1:-1] >= inner[2:]) & (inner[1:-1] > 0)))
    assert peaks >= 3


def test_the_fan_leaves_the_source_both_ways_along_one_axis() -> None:
    """A grating's orders lie either side of the source on a line across the
    grooves, so the fan is two opposite wedges and nothing to the sides. A
    glow, or a wedge one way only, is something else."""
    # The source where the frame's four middle pixels meet, so that the frame
    # turned half round has it in the same place.
    middle = (159.5 / 320, 119.5 / 240)
    for seed in range(4):
        light = _fan_light(middle, seed, wipe_fan_spread_range_deg=(10.0, 10.0)).sum(axis=-1)
        # Either side of the source alike.
        turned = light[::-1, ::-1]
        assert float(np.abs(light - turned).mean()) < 0.1 * float(light.mean())
        t = SunFlare(p=1.0, flare_position=middle, **_FAN_ONLY)
        t.set_random_seed(seed)
        axis = t.get_params_dependent_on_data({"shape": (240, 320, 3)}, {})["wipe_fan"][1]
        yy, xx = np.mgrid[0:240, 0:320]
        direction = np.arctan2(yy - 119.5, xx - 159.5)
        off_axis = np.abs(((direction - axis + np.pi / 2) % np.pi) - np.pi / 2)
        far = np.hypot(yy - 119.5, xx - 159.5) > 40
        beside = light[far & (off_axis > np.deg2rad(40.0))]
        along = light[far & (off_axis < np.deg2rad(10.0))]
        assert float(beside.mean()) < 0.02 * float(along.mean())


def test_a_sun_outside_the_frame_throws_its_fan_across_it() -> None:
    """The dome is lit by a sun the lens does not image, and its grooves turn
    that light into the field of view. The fan is drawn to cross the frame,
    and its bright rays there add about the strength asked for: not one
    peak of that strength and a fan too faint to see behind it."""
    for seed in range(6):
        light = _fan_light((0.8, -0.3), seed, wipe_fan_strength_range=(0.2, 0.2))
        bright = float(np.percentile(light.max(axis=-1), 99.0))
        assert 0.1 < bright < 0.6, (seed, bright)
        assert float((light.max(axis=-1) > 0.02).mean()) > 0.1


def _bands_across(seed: int) -> float:
    """How far a fan's rays agree in colour at each distance from the source, 0 to 1.

    The length of the rays' mean colour, as red and blue against green,
    over the mean length of their colours: 1 where every ray is the same
    colour at that distance, towards 0 where each is its own.
    """
    strip, _ = wipe_fan_texture(seed, 30.0, (4.0, 4.0), 0.8)
    sines = np.linspace(0.0, 0.8, strip.shape[1])
    part = strip[:, (sines > 0.15) & (sines < 0.6)].astype(np.float64)
    light = part.sum(axis=-1) + 1e-12
    colour = np.stack([part[..., 0] - part[..., 1], part[..., 2] - part[..., 1]], axis=-1)
    colour /= light[..., None]
    together = (colour * light[..., None]).sum(axis=0) / light.sum(axis=0)[..., None]
    apart = (np.linalg.norm(colour, axis=-1) * light).sum(axis=0) / light.sum(axis=0)
    return float((np.linalg.norm(together, axis=-1) / np.maximum(apart, 1e-9)).mean())


def test_each_ray_of_a_fan_is_in_its_own_colours(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strokes of a cloth differ in the spacing of their grooves by a
    tenth or so, which from the second order on is half an order: beside a
    ray that is pink at some distance from the sun lies one that is green
    there. A wiped window in the sun shows that, patches of colour along
    the rays and no rings round the sun. Were every stroke's grooves the
    same distance apart the rays would agree and the colours lie in arcs:
    that is what one spacing does, and it is not what is seen."""
    of_a_cloth = float(np.mean([_bands_across(seed) for seed in range(6)]))
    _one_spacing(monkeypatch)
    of_one_spacing = float(np.mean([_bands_across(seed) for seed in range(6)]))
    assert of_one_spacing > 0.8
    assert of_a_cloth < 0.7 * of_one_spacing


def test_a_fan_is_an_even_field_of_light_whose_colour_varies() -> None:
    """The strokes lie side by side over the dome, so their rays tile the
    fan: across it, at one distance from the sun, the light is nearly even
    and it is the colour that changes from ray to ray. Bright rays with
    dark between them, each faintly tinted, are a few scratches and not a
    wiped surface."""
    uneven, coloured = [], []
    for seed in range(6):
        strip, half_span = wipe_fan_texture(seed, 30.0, (3.5, 3.5), 0.8)
        sines = np.linspace(0.0, 0.8, strip.shape[1])
        # The middle of the fan, where its strength is not falling off to
        # the sides, from the second order to the fifth.
        rows = np.abs(np.linspace(-1.0, 1.0, strip.shape[0])) * np.rad2deg(half_span) < 8.0
        part = strip[rows][:, (sines > 0.3) & (sines < 0.7)].astype(np.float64)
        light = part.sum(axis=-1)
        uneven.append(float((light.std(axis=0) / light.mean(axis=0)).mean()))
        tint = (part[..., 0] + part[..., 2] - 2.0 * part[..., 1]) / light
        coloured.append(float(tint.std(axis=0).mean()))
    assert float(np.mean(uneven)) < 0.3
    assert float(np.mean(coloured)) > 0.15


def test_a_ray_changes_colour_along_its_length_out_of_step_with_its_orders() -> None:
    """Each stretch of a ray is seen through its own stretch of the dome and
    thrown by the grooves there, whose spacing wanders across a stroke: so
    a ray is patches of colour a few degrees long and not one regular run
    of bands, and two rays of the same spacing fall out of step."""
    from surmentations.lens import sun_flare

    strip, _ = wipe_fan_texture(4, 30.0, (3.5, 3.5), 0.8)
    sines = np.linspace(0.0, 0.8, strip.shape[1])
    part = strip[:, (sines > 0.3) & (sines < 0.7)].astype(np.float64)
    part = part[part.sum(axis=(1, 2)) > 0.2 * part.sum(axis=(1, 2)).max()]
    tint = (part[..., 0] + part[..., 2] - 2.0 * part[..., 1]) / part.sum(axis=-1)
    tint = tint - tint.mean(axis=1, keepdims=True)
    # How far along a ray its colour is still what it was: by half an order
    # of this spacing, 0.076 in the sine, a regular run of bands has turned
    # to the opposite colour and by a whole one is itself again.
    step = float(sines[1] - sines[0])
    whole = int(round(0.535 / 3.5 / step))
    alike = float((tint[:, :-whole] * tint[:, whole:]).mean() / (tint**2).mean())
    assert alike < 0.35
    assert sun_flare._FAN_SPACING_WANDER > 0.0


def test_one_groove_alone_colours_its_streak_only_weakly() -> None:
    """A single scratch is a slit and has no orders: it spreads each
    wavelength across itself to a first dark place at wavelength over
    width, further for red than for blue. So its streak is white near the
    sun, reddens where the blue is already going dark, and has none of a
    grating's spectra."""
    from surmentations.lens.sun_flare import slit_light

    sines = np.linspace(0.0, 0.7, 400)
    streak = slit_light(np.array(1000.0), sines)
    # Dark places at wavelength / width: blue's nearest the source.
    dark = [float(sines[int(np.argmin(streak[:, channel]))]) for channel in range(3)]
    assert dark[2] < dark[1] < dark[0]
    assert dark[1] == pytest.approx(0.55, abs=0.02)
    near = streak[sines < 0.1]
    assert float(np.ptp(near, axis=1).max()) < 0.1
    towards_dark = streak[(sines > 0.38) & (sines < 0.44)]
    assert float((towards_dark[:, 0] / towards_dark[:, 2]).min()) > 2.0
    # Twice as wide, half as far.
    wider = slit_light(np.array(2000.0), sines)
    assert float(sines[int(np.argmin(wider[:250, 1]))]) == pytest.approx(0.275, abs=0.02)


def test_the_orders_lie_at_the_angle_off_the_sun_wherever_the_sun_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dome faces the lens wherever the lens looks through it, so its
    grooves turn the sunlight by the whole angle between the sun and the
    direction seen: green of the first order where the sine of that angle
    is the wavelength over the spacing, 15.5 degrees at 2 um, for a sun on
    the axis and for one 35 degrees off it alike. On the sensor those are
    different distances, since a lens draws the same angle out longer away
    from its axis: 111 px from a sun on the axis of a lens of 400 px, and
    138 px from the other towards the axis."""
    from surmentations.lens.sun_flare import add_wipe_fan, sine_off_source

    _one_spacing(monkeypatch)
    strip, half_span = wipe_fan_texture(1, 12.0, (2.0, 2.0), 1.0)
    height, width, focal = 480, 640, 400.0
    found = []
    for off_axis_deg in (0.0, 35.0):
        source = (319.5, 239.5 - focal * float(np.tan(np.deg2rad(off_axis_deg))))
        light = np.zeros((height, width, 3), dtype=np.float32)
        add_wipe_fan(light, source, np.pi / 2.0, strip, half_span, 1.0, 1.0, focal)
        column = light[:, 300:340].sum(axis=1)
        rows = np.arange(height)
        sines = np.array(
            [sine_off_source((319.5, float(row)), source, (height, width), focal) for row in rows]
        )
        # Below the source and inside the second order.
        first_order = (rows > source[1] + 5) & (sines < 0.4)
        greenness = column[:, 1] - 0.5 * (column[:, 0] + column[:, 2])
        greenest = int(rows[first_order][int(np.argmax(greenness[first_order]))])
        found.append((float(sines[greenest]), greenest - source[1]))
    (on_axis, near), (off_axis, far) = found
    assert on_axis == pytest.approx(0.535 / 2.0, abs=0.03)
    assert off_axis == pytest.approx(0.535 / 2.0, abs=0.03)
    assert near == pytest.approx(111.0, abs=12.0)
    assert far == pytest.approx(138.0, abs=12.0)


def test_the_fan_ends_a_right_angle_from_the_sun() -> None:
    """Past a right angle from the sun the dome is turned away from it and
    in its own shadow. The light on the dome falls as the cosine of the
    angle up to there, so the fan fades out and does not stop at an edge."""
    from surmentations.lens.sun_flare import add_wipe_fan, sine_off_source

    strip, half_span = wipe_fan_texture(2, 30.0, (3.0, 3.0), 1.0)
    height, width, focal = 240, 640, 160.0
    source = (30.0, 119.5)
    light = np.zeros((height, width, 3), dtype=np.float32)
    add_wipe_fan(light, source, 0.0, strip, half_span, 1.0, 1.0, focal)
    row = light[100:140].max(axis=(0, 2))
    centre = (width - 1) / 2.0
    angle = np.rad2deg(
        np.arctan((np.arange(width) - centre) / focal) - np.arctan((source[0] - centre) / focal)
    )
    assert sine_off_source((639.0, 119.5), source, (height, width), focal) == 1.0
    assert float(row[angle > 90.5].max()) == 0.0
    assert float(row[(angle > 30.0) & (angle < 60.0)].mean()) > 0.05
    # No step at the end: the last degrees before it are the faintest.
    assert float(row[(angle > 86.0) & (angle < 90.0)].max()) < 0.2 * float(
        row[(angle > 30.0) & (angle < 60.0)].mean()
    )


def test_a_sensor_tells_apart_the_orders_an_eye_adds_up() -> None:
    """A camera's colour filters are narrower than the eye's and its red
    stops at the infrared-cut filter. Light through several orders at once
    is a comb of wavelengths, and at a path difference of 2 to 2.6 um, the
    fourth and fifth orders, the sensor sees it well coloured where the
    eye's wider channels have added it up to a pale tint."""
    from surmentations.utils.spectral import sensor_rgb, wavelength_to_rgb

    peaks = sensor_rgb(np.array([605.0, 535.0, 460.0]))
    assert np.argmax(peaks, axis=1).tolist() == [0, 1, 2] and peaks.max(axis=1).min() > 0.99
    assert float(sensor_rgb(np.array([700.0]))[0, 0]) < 0.01 < float(
        wavelength_to_rgb(np.array([700.0]))[0, 0]
    )
    visible = np.arange(380.0, 781.0, 2.0)
    orders = np.arange(1, 20)

    def saturation(colour_of: Callable[[np.ndarray], np.ndarray]) -> float:
        """Mean over the paths of how far the three channels differ, white being 0."""
        white = colour_of(visible).sum(axis=0)
        found = []
        for path_nm in np.arange(2000.0, 2600.0, 20.0):
            mixed = (colour_of(path_nm / orders) / orders[:, None]).sum(axis=0) / white
            found.append(float(np.ptp(mixed) / mixed.max()))
        return float(np.mean(found))

    assert saturation(sensor_rgb) > 0.45
    assert saturation(sensor_rgb) > 1.5 * saturation(wavelength_to_rgb)


def test_the_fan_is_drawn_after_everything_older_than_it() -> None:
    """A flare drawn with a fan is the flare drawn without, and a fan: the
    fan's draws come last, so that asking for one re-rolls nothing else."""
    shape = {"shape": (240, 320, 3)}
    # Whatever is drawn after the thing in question is switched off: it is
    # drawn from where the thing left the generator.
    none_newer = {"dust_scatter_probability": 0.0, "glint_starburst_probability": 0.0}
    for seed in range(5):
        drawn = []
        for probability in (0.0, 1.0):
            t = SunFlare(p=1.0, wipe_fan_probability=probability, **none_newer)
            t.set_random_seed(seed)
            drawn.append(t.get_params_dependent_on_data(shape, {}))
        without, with_fan = drawn
        assert without.pop("wipe_fan") is None
        assert with_fan.pop("wipe_fan") is not None
        assert without == with_fan
        # And the dome's dust after the fan.
        dusted = []
        for probability in (0.0, 1.0):
            t = SunFlare(
                p=1.0,
                wipe_fan_probability=0.0,
                dust_scatter_probability=probability,
                glint_starburst_probability=0.0,
            )
            t.set_random_seed(seed)
            dusted.append(t.get_params_dependent_on_data(shape, {}))
        clean, dusty = dusted
        assert clean.pop("dust") is None and dusty.pop("dust") is not None
        assert clean == dusty
        # And the starbursts on the frame's glints after the dust.
        glinting = []
        for probability in (0.0, 1.0):
            t = SunFlare(p=1.0, glint_starburst_probability=probability)
            t.set_random_seed(seed)
            glinting.append(t.get_params_dependent_on_data(shape, {}))
        plain, starred = glinting
        assert plain.pop("glint_starbursts") is None
        assert starred.pop("glint_starbursts") is not None
        assert plain == starred


def test_fast_mode_draws_the_same_fan() -> None:
    """Fast mode reads the fan at every other pixel; it must be the same fan,
    softened by no more than that."""
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    frames = []
    for fast in (False, True):
        mode.set_fast(fast)
        try:
            t = SunFlare(p=1.0, flare_position=(0.7, -0.2), **_FAN_ONLY)
            t.set_random_seed(2)
            frames.append(t(image=frame)["image"].astype(np.float32))
        finally:
            mode.set_fast(False)
    exact, fast_frame = frames
    assert float((exact - 40.0).max()) > 30.0
    assert float(np.abs(exact - fast_frame).mean()) < 1.0


# -- Dust on the dome, lit by the sun -----------------------------------------


def test_dust_is_a_veil_brightest_towards_the_sun_and_nowhere_absent() -> None:
    """A grain scatters mostly forwards, so the veil is brightest where the
    frame looks nearest the sun, and a little to all sides, so no part of
    the frame is free of it. An even grey veil is fog; a glow round the
    source alone is the lens's own glare."""
    height, width, focal = 240, 320, 260.0
    veil = dust_scatter(height, width, (290.0, -40.0), focal, 3000, 12.0, seed=1).max(axis=-1)
    towards, away = float(veil[:60, 220:].mean()), float(veil[180:, :100].mean())
    assert towards > 2.0 * away
    assert float(np.percentile(veil, 1)) > 0.01 * towards
    # A sun in the frame is the same veil about another place.
    inside = dust_scatter(height, width, (80.0, 60.0), focal, 3000, 12.0, seed=1).max(axis=-1)
    assert float(inside[30:90, 50:110].mean()) > 3.0 * float(inside[180:, 220:].mean())


def test_the_veil_is_the_fine_dust_and_the_coarse_grains_a_share_of_it_by_their_number() -> None:
    """Most dust is too fine to show singly: the veil is there whatever the
    number of coarse grains, and its level, the grain evened out, is what
    the strength scales. More coarse grains are more mottle, not a brighter
    veil."""

    def veil_and_mottle(count: int) -> tuple[float, float]:
        veil = dust_scatter(240, 320, (290.0, -40.0), 260.0, count, 12.0, seed=3).max(axis=-1)
        even = cv2.GaussianBlur(veil, (0, 0), 12.0)
        return float(even.max()), float(np.abs(veil - even).mean())

    few_level, few_mottle = veil_and_mottle(150)
    many_level, many_mottle = veil_and_mottle(4000)
    assert few_level == pytest.approx(1.0, abs=0.2)
    assert many_level == pytest.approx(1.0, abs=0.2)
    assert many_mottle > 2.0 * few_mottle


def test_a_grain_is_the_apertures_disc() -> None:
    """A grain on the dome is far inside the near limit of focus, so it is
    the aperture's image: as wide as the disc asked for, an open iris's
    wide and a stopped-down one's small. Drawn as a point it would be
    sensor dust."""
    for disc_px in (10.0, 28.0):
        grains = dust_scatter(
            240, 320, (160.0, -400.0), 2000.0, 12, disc_px, seed=5, coarse_only=True
        ).max(axis=-1)
        lit = (grains > 0.5 * float(grains.max())).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(lit)
        widths = [stats[index, cv2.CC_STAT_WIDTH] for index in range(1, count)]
        assert widths, disc_px
        assert float(np.median(widths)) == pytest.approx(disc_px, rel=0.35)


def test_the_fan_keeps_its_colour_under_the_dust() -> None:
    """Both are added light and the veil is white, so it takes contrast
    from the fan and no colour: the rays are as far from grey under the
    dust as without it. A veil laid over the fan, as paint is, would grey
    them."""

    def colour(**dust: object) -> float:
        black = np.zeros((240, 320, 3), dtype=np.uint8)
        settings = {**_FAN_ONLY, "wipe_fan_strength_range": (0.4, 0.4), **dust}
        t = SunFlare(p=1.0, flare_position=(0.8, -0.3), **settings)
        t.set_random_seed(1)
        out = srgb_to_linear(t(image=black)["image"].astype(np.float32) / 255.0)
        return float(np.percentile(out.max(axis=-1) - out.min(axis=-1), 99))

    bare = colour()
    dusted = colour(dust_scatter_probability=1.0, dust_scatter_strength_range=(0.3, 0.3))
    assert bare > 0.03
    assert dusted > 0.8 * bare


# -- Starbursts on the sun's glints -------------------------------------------


def _frame_with_glints() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """A dull frame with three small clipped highlights and a clipped wall."""
    frame = np.full((240, 320, 3), 60, dtype=np.uint8)
    glints = [(80, 60), (200, 150), (262, 92)]
    for x, y in glints:
        frame[y - 1 : y + 2, x - 1 : x + 2] = 255
    frame[190:240, 0:110] = 255
    # Bright, and not clipped: a white car.
    frame[20:30, 150:170] = 215
    return frame, glints


def test_glints_are_the_frame_s_small_clipped_highlights() -> None:
    """The sun in a curve of chrome is a point far over the exposure, so it
    clips white over a few pixels. A clipped wall or sky is no point, and a
    bright thing that is not clipped is no image of the sun."""
    frame, placed = _frame_with_glints()
    found = find_glints(frame)
    assert sorted((round(x), round(y)) for x, y, _ in found) == sorted(placed)
    assert all(0.0 < size <= 1.0 for _, _, size in found)
    as_float = find_glints(frame.astype(np.float32) / 255.0)
    assert [(round(x), round(y)) for x, y, _ in as_float] == [
        (round(x), round(y)) for x, y, _ in found
    ]
    assert find_glints(np.full((240, 320, 3), 60, dtype=np.uint8)) == []


def _spikes_round(light: np.ndarray, x: float, y: float) -> np.ndarray:
    """The light on a circle 8 px round a point, by direction, a degree a step."""
    angles = np.deg2rad(np.arange(360.0))
    map_x = (x + 8.0 * np.cos(angles)).astype(np.float32).reshape(1, -1)
    map_y = (y + 8.0 * np.sin(angles)).astype(np.float32).reshape(1, -1)
    return cv2.remap(light.sum(axis=-1), map_x, map_y, cv2.INTER_LINEAR).ravel()


def test_every_glint_has_the_iris_s_spikes_at_the_same_angles() -> None:
    """The spikes are diffraction at the straight edges of the iris, each
    edge throwing light across itself, and there is one iris: four edges
    give four spikes, at the same angles on every glint in the frame, and
    turning the iris turns them all. Spikes that differed from glint to
    glint would be something on the glints."""
    glints = [(80.0, 60.0, 1.0), (200.0, 150.0, 1.0)]

    def profiles(rotation: float) -> list[np.ndarray]:
        """The light round each glint, by direction, for an iris turned that far."""
        light = np.zeros((240, 320, 3), dtype=np.float32)
        add_glint_starbursts(light, glints, 1.0, 4, rotation)
        return [_spikes_round(light, x, y) for x, y, _ in glints]

    first, second = profiles(0.3)
    assert float(np.corrcoef(first, second)[0, 1]) > 0.98
    lit = first > 0.5 * float(first.max())
    spikes = int(np.sum(lit & ~np.roll(lit, 1)))
    assert spikes == 4
    # A quarter turn of a four-edged iris is the same iris; an eighth is not.
    quarter, _ = profiles(0.3 + np.pi / 2.0)
    eighth, _ = profiles(0.3 + np.pi / 4.0)
    assert float(np.corrcoef(first, quarter)[0, 1]) > 0.95
    assert float(np.corrcoef(first, eighth)[0, 1]) < 0.3
    assert float(np.corrcoef(first, np.roll(eighth, -45))[0, 1]) > 0.95


def test_a_flare_puts_starbursts_on_the_frame_s_glints_and_nowhere_else() -> None:
    """Found in the frame itself: light is added round each small clipped
    highlight, none round a place that has no highlight, and a frame with
    no glints is the frame the flare would have made without them."""
    frame, placed = _frame_with_glints()
    settings = {
        **_FAN_ONLY,
        "wipe_fan_probability": 0.0,
        "glint_starburst_strength_range": (0.5, 0.5),
        "aperture_blades_range": (4, 4),
    }

    def flared(image: np.ndarray, probability: float) -> np.ndarray:
        """The frame under a flare whose glints have starbursts with that chance."""
        t = SunFlare(
            p=1.0, flare_position=(0.5, -0.4), glint_starburst_probability=probability, **settings
        )
        t.set_random_seed(4)
        return t(image=image)["image"].astype(np.float32)

    added = (flared(frame, 1.0) - flared(frame, 0.0)).sum(axis=-1)
    for x, y in placed:
        assert float(added[y - 12 : y + 13, x - 12 : x + 13].max()) > 40.0
    away = np.ones(added.shape, dtype=bool)
    for x, y in placed:
        away[y - 16 : y + 17, x - 16 : x + 17] = False
    assert float(np.abs(added[away]).max()) == 0.0
    dull = np.full_like(frame, 60)
    assert np.array_equal(flared(dull, 1.0), flared(dull, 0.0))


def test_a_lamp_s_glare_asks_for_no_glints() -> None:
    """``SourceGlare`` draws a flare for each lamp of a night frame, and the
    sun's glints are no part of one: its flares draw nothing for them, and
    so are the flares they were."""
    from surmentations.lens import SourceGlare

    flare = SourceGlare()._flare
    assert flare.glint_starburst_probability == 0.0
    flare.set_random_seed(0)
    drawn = flare.get_params_dependent_on_data({"shape": (240, 320, 3)}, {})
    assert drawn["glint_starbursts"] is None
    assert drawn["wipe_fan"] is None and drawn["dust"] is None
