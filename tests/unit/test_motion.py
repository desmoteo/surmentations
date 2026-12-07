"""SubjectMotion: what moved, as a slow shutter, a noise filter and a WDR pair show it."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from surmentations.camera import SubjectMotion
from surmentations.camera import motion as motion_module
from surmentations.camera.motion import (
    course_on_ground,
    exposure_samples,
    fill_behind,
    grain_levels,
    ground_point,
    image_velocity,
    road_course,
    time_kernel,
    viewing_angle,
)
from surmentations.depth.estimator import DepthEstimator
from surmentations.depth.provider import SharedDepthProvider
from surmentations.perception import SceneClass, SceneLabelEstimator
from surmentations.perception.vehicles import VehicleView, VehicleViewEstimator
from surmentations.utils.photometry import srgb_to_linear

HEIGHT, WIDTH, FOV, DISTANCE = 120, 320, 60.0, 20.0
FOCAL = (WIDTH / 2.0) / np.tan(np.deg2rad(FOV) / 2.0)
CENTRE = ((WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0)
# The car: a box wider than high, so seen from the side, in the middle of the frame.
CAR = (slice(50, 70), slice(140, 180))
ROAD = 110


class _Flat(DepthEstimator):
    """Everything at one distance: with the provider's range, ``DISTANCE`` metres."""

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """Half way between the provider's nearest and farthest, everywhere."""
        return np.full(image.shape[:2], 0.5, dtype=np.float32)


class _Named(SceneLabelEstimator):
    """A label estimator that returns one map."""

    def __init__(self, labels: np.ndarray) -> None:
        """Keep the map to return."""
        self.labels = labels

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """The one map, whatever the frame."""
        return self.labels


def _scene(
    car: int = 200, kind: SceneClass = SceneClass.VEHICLE
) -> tuple[np.ndarray, SharedDepthProvider]:
    """A flat grey road with one car on it, and a provider that knows which pixels it is."""
    image = np.full((HEIGHT, WIDTH, 3), ROAD, dtype=np.uint8)
    image[CAR] = car
    labels = np.full((HEIGHT, WIDTH), int(SceneClass.ROAD), dtype=np.uint8)
    labels[CAR] = int(kind)
    provider = SharedDepthProvider(
        _Flat(), depth_range_m=(DISTANCE - 0.001, DISTANCE + 0.001), labels=_Named(labels)
    )
    return image, provider


def _motion(provider: SharedDepthProvider, **settings: object) -> SubjectMotion:
    """Everything moving at 10 m/s, a tenth of a second open, level camera, no filter, no WDR."""
    arguments: dict[str, object] = {
        "moving_share_range": (1.0, 1.0),
        "vehicle_speed_range_mps": (10.0, 10.0),
        "pedestrian_speed_range_mps": (10.0, 10.0),
        "exposure_time_range_s": (0.05, 0.05),
        "trail_probability": 0.0,
        "wdr_probability": 0.0,
        "horizontal_fov_range_deg": (FOV, FOV),
        "camera_pitch_range_deg": (0.0, 0.0),
        **settings,
    }
    transform = SubjectMotion(depth_provider=provider, p=1.0, **arguments)
    transform.set_random_seed(0)
    return transform


@pytest.fixture(autouse=True)
def _straight_across(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vehicles keep exactly to the course read for them, so that distances can be checked.

    And a car is twice as long as high, which makes the scene's car, a box
    twice as wide as high seen level, a car seen exactly side-on.
    """
    monkeypatch.setattr(motion_module, "_HEADING_SPREAD_DEG", 0.0)
    monkeypatch.setitem(motion_module._VEHICLE_SIZE_M, "car", (3.0, 1.5, 1.5))


def _linear(image: np.ndarray) -> np.ndarray:
    """The green channel of ``image`` in linear light."""
    return srgb_to_linear(image.astype(np.float32) / 255.0)[..., 1]


# ----------------------------------------------------------------- the geometry


def test_speed_across_the_picture_is_speed_over_distance_through_the_lens() -> None:
    """``f v / Z``: twice as far is half as fast. A blur of a fixed number
    of pixels would smear a car at 200 m as it does one at 20."""
    args = (CENTRE[0], CENTRE[1])
    near = image_velocity(*args, 20.0, 10.0, 0.0, FOCAL, 0.0, CENTRE)
    far = image_velocity(*args, 40.0, 10.0, 0.0, FOCAL, 0.0, CENTRE)
    assert near[0] == pytest.approx(FOCAL * 10.0 / 20.0) and near[1] == pytest.approx(0.0)
    assert far[0] == pytest.approx(near[0] / 2.0)


def test_a_mover_going_straight_away_closes_on_the_vanishing_point() -> None:
    """Down the axis of a level camera nothing moves across the picture at
    all, and off it, towards the centre. Seen from a camera looking down,
    going away is going up the frame."""
    assert image_velocity(*CENTRE, 20.0, 10.0, np.pi / 2, FOCAL, 0.0, CENTRE) == pytest.approx(
        (0.0, 0.0)
    )
    right = image_velocity(
        CENTRE[0] + 80, CENTRE[1] + 30, 20.0, 10.0, np.pi / 2, FOCAL, 0.0, CENTRE
    )
    assert right[0] < 0.0 and right[1] < 0.0
    pitched = image_velocity(*CENTRE, 20.0, 10.0, np.pi / 2, FOCAL, np.deg2rad(30.0), CENTRE)
    assert pitched[0] == pytest.approx(0.0) and pitched[1] == pytest.approx(
        -FOCAL * 10.0 * np.sin(np.deg2rad(30.0)) / 20.0
    )


# ----------------------------------------------------------------- the pieces


def test_a_kernel_puts_the_layer_where_its_samples_say() -> None:
    """Three pixels right is three pixels right, not left, and half a pixel
    is shared by the two it lies between."""
    dot = np.zeros((9, 21), dtype=np.float32)
    dot[4, 10] = 1.0
    taps, anchor = time_kernel([(3.0, 0.0, 1.0)])
    moved = cv2.filter2D(dot, -1, taps, anchor=anchor, borderType=cv2.BORDER_CONSTANT)
    assert moved[4, 13] == pytest.approx(1.0) and moved.sum() == pytest.approx(1.0)
    taps, anchor = time_kernel([(-2.5, 1.0, 0.6)])
    moved = cv2.filter2D(dot, -1, taps, anchor=anchor, borderType=cv2.BORDER_CONSTANT)
    assert moved[5, 7] == pytest.approx(0.3) and moved[5, 8] == pytest.approx(0.3)


def test_an_exposure_is_an_even_line_about_where_the_mover_is() -> None:
    """Open or shut: every place along the path counts the same, and the
    middle of the path is where the mover is annotated."""
    samples = exposure_samples((8.0, -4.0))
    assert sum(weight for _, _, weight in samples) == pytest.approx(1.0)
    assert len({round(weight, 9) for _, _, weight in samples}) == 1
    xs, ys = [s[0] for s in samples], [s[1] for s in samples]
    assert min(xs) == pytest.approx(-4.0) and max(xs) == pytest.approx(4.0)
    assert min(ys) == pytest.approx(-2.0) and max(ys) == pytest.approx(2.0)
    assert np.diff(xs).max() <= 0.5 + 1e-9


def test_what_is_behind_a_mover_is_filled_from_round_it() -> None:
    """A hole in a ramp is filled with the ramp, near enough, and nothing
    outside the hole is touched. Left as it was, the mover's own pixels
    would show through its smear."""
    ramp = np.linspace(0.2, 0.6, 64, dtype=np.float32)[None, :, None] * np.ones(
        (40, 1, 3), np.float32
    )
    holed = ramp.copy()
    hole = np.zeros((40, 64), dtype=bool)
    hole[14:26, 24:40] = True
    holed[hole] = 1.0
    filled = fill_behind(holed, hole, 3.0)
    assert np.array_equal(filled[~hole], holed[~hole])
    assert float(np.abs(filled[hole] - ramp[hole]).max()) < 0.05


# ----------------------------------------------------------------- the shutter


def test_a_slow_shutter_smears_the_mover_along_its_path_and_keeps_its_light() -> None:
    """The car is spread over its travel in the exposure, ``f v T / Z``
    pixels, and what it adds to the road is the same in all, in linear
    light. A blur of the whole frame would soften the road's own edges; a
    blur in code values would lose light."""
    image, provider = _scene()
    transform = _motion(provider)
    out = transform(image=image)["image"]
    travel = FOCAL * 10.0 / DISTANCE * 0.05
    over_road = _linear(out) - _linear(np.full_like(image, ROAD))
    car_light = _linear(image) - _linear(np.full_like(image, ROAD))
    assert float(over_road.sum()) == pytest.approx(float(car_light.sum()), rel=0.03)
    columns = np.nonzero(over_road[60] > 0.01 * car_light.max())[0]
    assert columns.max() - columns.min() + 1 == pytest.approx(40 + travel, abs=3.0)
    # Across the view only: the car is no taller.
    rows = np.nonzero(over_road[:, 160] > 0.05 * car_light.max())[0]
    assert rows.min() >= 48 and rows.max() <= 71
    # And nothing far from it has changed.
    assert np.array_equal(out[:, :90], image[:, :90]) and np.array_equal(
        out[:, 230:], image[:, 230:]
    )


def test_a_longer_exposure_and_a_nearer_mover_smear_further() -> None:
    def spread(exposure: float, speed: float = 10.0) -> int:
        image, provider = _scene()
        out = _motion(
            provider,
            exposure_time_range_s=(exposure, exposure),
            vehicle_speed_range_mps=(speed, speed),
        )(image=image)["image"]
        return int((np.abs(out[60].astype(int) - image[60].astype(int)).max(axis=-1) > 1).sum())

    assert spread(0.01) < spread(0.04) < spread(0.08)
    assert spread(0.04, speed=3.0) < spread(0.04, speed=15.0)


def test_what_is_parked_or_unlabelled_is_left_alone() -> None:
    """A parked car and a moving one are the same pixels: with none drawn
    to move, or no labels to say what could, the frame is the frame."""
    image, provider = _scene()
    assert np.array_equal(
        _motion(provider, moving_share_range=(0.0, 0.0))(image=image)["image"], image
    )
    bare = SharedDepthProvider(_Flat(), depth_range_m=(19.0, 21.0))
    assert np.array_equal(_motion(bare)(image=image)["image"], image)
    with pytest.raises(ValueError, match="depth_provider"):
        SubjectMotion(depth_provider=None, p=1.0)  # type: ignore[arg-type]


def test_people_move_too_and_any_way() -> None:
    image, provider = _scene(kind=SceneClass.PERSON)
    transform = _motion(provider, pedestrian_speed_range_mps=(2.0, 2.0))
    headings = set()
    for seed in range(8):
        transform.set_random_seed(seed)
        params = transform.get_params_dependent_on_data({"shape": image.shape}, {"image": image})
        (mover,) = params["movers"]
        assert float(np.hypot(*mover.velocity)) <= FOCAL * 2.0 / DISTANCE + 1e-6
        headings.add((mover.velocity[0] > 0, abs(mover.velocity[0]) > abs(mover.velocity[1])))
    assert len(headings) >= 2


def test_a_smear_is_never_longer_than_the_frame_can_carry() -> None:
    """A lorry at 30 m/s two metres from the lens crosses the frame in an
    exposure; what is behind it would be a guess over half the picture."""
    image = np.full((HEIGHT, WIDTH, 3), ROAD, dtype=np.uint8)
    image[CAR] = 200
    labels = np.full((HEIGHT, WIDTH), int(SceneClass.ROAD), dtype=np.uint8)
    labels[CAR] = int(SceneClass.VEHICLE)
    near = SharedDepthProvider(_Flat(), depth_range_m=(1.999, 2.001), labels=_Named(labels))
    transform = _motion(
        near, vehicle_speed_range_mps=(30.0, 30.0), exposure_time_range_s=(0.08, 0.08)
    )
    params = transform.get_params_dependent_on_data({"shape": image.shape}, {"image": image})
    (mover,) = params["movers"]
    assert float(np.hypot(*mover.velocity)) * 0.08 <= 0.12 * np.hypot(HEIGHT, WIDTH) + 1e-6


# ----------------------------------------------------------------- the noise filter


def _velocity(transform: SubjectMotion, image: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """The velocity across the picture that ``seed`` draws for the scene's one mover."""
    transform.set_random_seed(seed)
    params = transform.get_params_dependent_on_data({"shape": image.shape}, {"image": image})
    (mover,) = params["movers"]
    return mover.velocity


def test_a_noise_filter_trails_a_faint_mover_behind_it_and_not_ahead() -> None:
    """The filter remembers where the mover was, not where it will be: the
    tail points back the way it came. A symmetric smear is a shutter's."""
    image, provider = _scene(car=ROAD + 14)
    settings = dict(
        exposure_time_range_s=(0.002, 0.002),
        trail_probability=1.0,
        trail_weight_range=(0.8, 0.8),
        trail_threshold_range=(0.5, 0.5),
        frame_rate_range_hz=(25.0, 25.0),
    )
    transform = _motion(provider, **settings)
    forward = _velocity(transform, image)[0] > 0
    transform.set_random_seed(0)
    out = transform(image=image)["image"].astype(np.float32)
    lift = (out[60, :, 1] - ROAD).clip(min=0)
    behind = lift[100:140].sum() if forward else lift[180:220].sum()
    ahead = lift[180:220].sum() if forward else lift[100:140].sum()
    assert behind > 20.0 and ahead < 0.05 * behind
    # Each frame back is fainter than the one after it.
    step = FOCAL * 10.0 / DISTANCE / 25.0
    first = 140 - int(step / 2) if forward else 180 + int(step / 2)
    second = first - int(step) if forward else first + int(step)
    assert lift[first] > lift[second] > 0.0


def test_the_filter_passes_a_mover_it_can_tell_from_noise() -> None:
    """A white car on a dark road differs from what was there by far more
    than noise, and a motion-adaptive filter does not average across it.
    A plain recursive average would hang a dozen bright echoes behind it."""
    image, provider = _scene(car=240)
    out = _motion(
        provider,
        exposure_time_range_s=(0.002, 0.002),
        frame_rate_range_hz=(25.0, 25.0),
        trail_probability=1.0,
        trail_weight_range=(0.8, 0.8),
        trail_threshold_range=(0.03, 0.03),
    )(image=image)["image"].astype(np.float32)
    # The road either side of the car, from two pixels off its ends, is road.
    for columns in (slice(90, 138), slice(182, 230)):
        assert float(np.abs(out[60, columns] - ROAD).max()) < 2.0
    assert float(np.abs(out[60, 144:176] - 240).max()) < 2.0


# ----------------------------------------------------------------- the two exposures


RATIO, LONG = 4.0, 0.04
# The middles of the two captures: half their sum apart.
APART = 0.5 * LONG * (1.0 + 1.0 / RATIO)
TRAVEL = FOCAL * 10.0 / DISTANCE  # pixels a second


def _wdr(provider: SharedDepthProvider, **settings: object) -> SubjectMotion:
    """A staggered pair four to one, the long capture 40 ms, clipping at a quarter of the range."""
    return _motion(
        provider,
        exposure_time_range_s=(LONG, LONG),
        wdr_probability=1.0,
        wdr_exposure_ratio_range=(RATIO, RATIO),
        readout_time_range_s=(0.0, 0.0),
        **settings,
    )


@pytest.fixture
def _no_tone_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """The long capture clips at one over the ratio of the picture's range: 0.25 here."""
    monkeypatch.setattr(motion_module, "_WDR_TONE_COMPRESSION", (1.0, 1.0))


def _columns(row: np.ndarray, level: float, within: float) -> np.ndarray:
    """The columns of a row of the picture that are within ``within`` of ``level``."""
    return np.nonzero(np.abs(row.astype(np.float32) - level) < within)[0]


@pytest.mark.usefixtures("_no_tone_mapping")
def test_a_bright_mover_is_where_the_short_capture_found_it_and_sharp() -> None:
    """Over the level the long capture clips at, the picture is the short
    capture's: taken after the long one, the middles half their sum apart,
    and a ratio shorter, so the mover is half that travel ahead of where
    the frame stands and hardly smeared. One exposure would smear it by
    the whole of the long one."""
    image, provider = _scene(car=250)
    transform = _wdr(provider)
    direction = np.sign(_velocity(transform, image)[0])
    transform.set_random_seed(0)
    out = transform(image=image)["image"]
    car = _columns(out[60, :, 1], 250, 12)
    assert float(car.mean()) == pytest.approx(159.5 + direction * TRAVEL * APART / 2.0, abs=1.0)
    # Nearly all of its forty columns at full brightness: a smear of the
    # short capture's travel, a pixel or two, and not of the long one's.
    assert len(car) >= 40 - TRAVEL * LONG / RATIO - 2


@pytest.mark.usefixtures("_no_tone_mapping")
def test_a_dark_mover_is_where_the_long_capture_found_it_and_smeared() -> None:
    """Under the clipping level the picture is the long capture's: earlier
    by half the gap, and smeared by the whole long exposure."""
    image, provider = _scene(car=30)
    transform = _wdr(provider)
    direction = np.sign(_velocity(transform, image)[0])
    transform.set_random_seed(0)
    out = transform(image=image)["image"]
    darker = np.nonzero(out[60, :, 1].astype(np.int32) < ROAD - 4)[0]
    assert float(darker.mean()) == pytest.approx(159.5 - direction * TRAVEL * APART / 2.0, abs=1.0)
    assert darker.max() - darker.min() + 1 == pytest.approx(40 + TRAVEL * LONG, abs=3.0)


@pytest.mark.usefixtures("_no_tone_mapping")
def test_a_dark_mover_on_a_bright_ground_leaves_a_grey_ghost_behind_it() -> None:
    """The ground is over the clipping level and comes from the short
    capture, where the mover has moved on. But where the mover covered a
    pixel for most of the long capture the long capture did not clip, and
    the picture there is its mixture of the two: a ghost, on the side the
    mover came from and not on the side it is going to."""
    image = np.full((HEIGHT, WIDTH, 3), 220, dtype=np.uint8)
    image[CAR] = 30
    labels = np.full((HEIGHT, WIDTH), int(SceneClass.ROAD), dtype=np.uint8)
    labels[CAR] = int(SceneClass.VEHICLE)
    provider = SharedDepthProvider(
        _Flat(), depth_range_m=(DISTANCE - 0.001, DISTANCE + 0.001), labels=_Named(labels)
    )
    transform = _wdr(provider)
    direction = np.sign(_velocity(transform, image)[0])
    transform.set_random_seed(0)
    row = out_row = transform(image=image)["image"][60, :, 1].astype(np.int32)
    del out_row
    # Where the short capture has the mover: all of it, sharp.
    ahead = 159.5 + direction * TRAVEL * APART / 2.0
    ghost = np.nonzero((row > 45) & (row < 200))[0]
    assert len(ghost) >= 2
    behind = ghost[(ghost - ahead) * direction < -20]
    in_front = ghost[(ghost - ahead) * direction > 20]
    assert len(behind) >= 2 and len(in_front) == 0


@pytest.mark.usefixtures("_no_tone_mapping")
def test_channels_that_clip_apart_are_taken_from_different_moments() -> None:
    """A sensor decides capture by capture for each colour. An orange mover
    on grey clips the long capture in red and not in blue, so its red is
    the short capture's and its blue the long one's, in two places: a
    colour at its edges that neither it nor the ground has. One exposure
    mixes mover and ground alike in every channel."""
    orange = (250, 120, 30)

    def off_the_mixing_line(**settings: object) -> float:
        image, provider = _scene()
        image[CAR] = orange
        transform = _motion(
            provider,
            exposure_time_range_s=(LONG, LONG),
            readout_time_range_s=(0.0, 0.0),
            **settings,
        )
        transform.set_random_seed(0)
        row = srgb_to_linear(transform(image=image)["image"][60].astype(np.float32) / 255.0)
        road, car = (
            srgb_to_linear(np.array(colour, dtype=np.float32) / 255.0)
            for colour in ((ROAD,) * 3, orange)
        )
        # How much mover the red says there is, and the blue that would go with it.
        share = (row[:, 0] - road[0]) / (car[0] - road[0])
        return float(np.abs(row[:, 2] - (road[2] + share * (car[2] - road[2]))).max())

    assert off_the_mixing_line() < 0.01
    assert off_the_mixing_line(wdr_probability=1.0, wdr_exposure_ratio_range=(RATIO, RATIO)) > 0.05


def test_a_capture_does_not_outlast_its_frame() -> None:
    """A slow shutter slows the stream: the frames a noise filter remembers
    are no closer together than the capture is long, both exposures of a
    pair counted."""
    image, provider = _scene()
    transform = _motion(
        provider,
        exposure_time_range_s=(0.1, 0.1),
        frame_rate_range_hz=(30.0, 30.0),
        wdr_probability=1.0,
        wdr_exposure_ratio_range=(RATIO, RATIO),
    )
    params = transform.get_params_dependent_on_data({"shape": image.shape}, {"image": image})
    assert params["frame_s"] == pytest.approx(0.1 * (1.0 + 1.0 / RATIO))


# ----------------------------------------------------------------- the readout, and the shadow


def test_a_rolling_shutter_leans_a_mover_by_its_travel_in_its_own_rows() -> None:
    """Rows are read one after another, so the foot of a tall mover is read
    later than its head and has gone further: it leans, by its speed times
    the share of the readout its height takes. The ground does not."""
    image = np.full((HEIGHT, WIDTH, 3), ROAD, dtype=np.uint8)
    tall = (slice(20, 100), slice(150, 170))
    image[tall] = 220
    labels = np.full((HEIGHT, WIDTH), int(SceneClass.ROAD), dtype=np.uint8)
    labels[tall] = int(SceneClass.PERSON)
    provider = SharedDepthProvider(
        _Flat(), depth_range_m=(DISTANCE - 0.001, DISTANCE + 0.001), labels=_Named(labels)
    )
    readout = 0.03
    transform = _motion(
        provider,
        exposure_time_range_s=(0.0005, 0.0005),
        pedestrian_speed_range_mps=(10.0, 10.0),
        readout_time_range_s=(readout, readout),
    )
    # A person walks any way: the first draw that takes this one well across.
    seed = next(
        seed
        for seed in range(20)
        if abs(_velocity(transform, image, seed)[0]) * readout * 60 / HEIGHT > 1.5
    )
    vx, vy = _velocity(transform, image, seed)
    transform.set_random_seed(seed)
    out = transform(image=image)["image"][..., 1].astype(np.float32) - ROAD

    def middle(row: int) -> float:
        weights = np.clip(out[row], 0, None)
        return float((weights * np.arange(WIDTH)).sum() / weights.sum())

    # Twenty rows inside either end, sixty rows apart.
    lean = middle(90) - middle(30)
    assert abs(vx) * readout * 60 / HEIGHT > 1.0, "the draw moved it too little across to tell"
    assert lean == pytest.approx(vx * readout * 60 / HEIGHT, abs=0.6)


def test_a_vehicle_takes_the_shadow_under_it_along() -> None:
    """The dark ground just under a vehicle is its shadow and moves with
    it; left behind, it is a sharp black patch under a smear. Ground no
    darker than the ground further off is no shadow, and neither is what
    is not ground."""
    from surmentations.camera.motion import with_contact_shadow

    ground = np.ones((HEIGHT, WIDTH), dtype=bool)
    brightness = np.full((HEIGHT, WIDTH), 0.4, dtype=np.float32)
    box, mask = (140, 50, 180, 70), np.ones((20, 40), dtype=bool)
    same_box, same_mask = with_contact_shadow(box, mask, ground, brightness)
    assert same_box == box and np.array_equal(same_mask, mask)

    brightness[70:75, 138:184] = 0.1  # the shadow: five rows under it, a little wider
    brightness[90:95, 140:180] = 0.1  # a dark patch well clear of it
    grown_box, grown_mask = with_contact_shadow(box, mask, ground, brightness)
    assert grown_box[1] == 50 and grown_box[3] == 75
    assert grown_box[0] <= 139 and grown_box[2] >= 182
    assert int(grown_mask.sum()) == pytest.approx(
        20 * 40 + 5 * (grown_box[2] - grown_box[0]), abs=12
    )

    ground[70:75] = False  # the same dark rows, called something else
    kept_box, _ = with_contact_shadow(box, mask, ground, brightness)
    assert kept_box == box


# ----------------------------------------------------------------- what it reports


def test_the_smear_is_reported_as_blur_on_the_mover_and_nowhere_else() -> None:
    image, provider = _scene()
    transform = _motion(provider)
    params = transform.get_params_dependent_on_data({"shape": image.shape}, {"image": image})
    planes = transform.legibility_planes(params, image, image)
    assert planes is not None
    travel = FOCAL * 10.0 / DISTANCE * 0.05
    assert float(planes["blur"][60, 160]) == pytest.approx(travel / np.sqrt(12.0), rel=1e-3)
    assert float(planes["blur"][10, 10]) == 0.0


# ----------------------------------------------------------------- the presets


def test_severity_is_a_darker_night_and_smears_further() -> None:
    """Each level opens the shutter longer and trusts the noise filter
    further, so each moves the frame more than the last; and the first
    still moves it."""
    from surmentations.presets.severity import SEVERITY

    changes = []
    for level in sorted(SEVERITY):
        samples = []
        for seed in range(10):
            image, provider = _scene(car=ROAD + 60)
            transform = SubjectMotion(
                depth_provider=provider,
                p=1.0,
                moving_share_range=(1.0, 1.0),
                horizontal_fov_range_deg=(FOV, FOV),
                **SEVERITY[level]["SubjectMotion"],
            )
            transform.set_random_seed(seed)
            out = transform(image=image)["image"].astype(np.float32)
            samples.append(float(np.abs(out - image).sum()))
        changes.append(float(np.mean(samples)))
    assert changes[0] > 0.0
    assert all(a < b for a, b in zip(changes, changes[1:], strict=False)), changes


# ----------------------------------------------------------------- which way a vehicle goes


def test_a_box_says_how_far_off_its_length_a_vehicle_is_seen() -> None:
    """End-on a car is as wide as it is wide, side-on as wide as it is long,
    and in between the box widens all the way. Seen from above, an end-on
    car is taller in the picture by its roof, so the same box is a car
    turned further."""
    length, width, height = 4.5, 1.8, 1.5
    assert viewing_angle(width / height, 0.0) == pytest.approx(0.0, abs=0.02)
    assert viewing_angle(length / height, 0.0) == pytest.approx(np.pi / 2, abs=0.02)
    angles = [viewing_angle(aspect, np.deg2rad(20.0)) for aspect in (0.6, 1.0, 1.4, 1.8, 2.2)]
    assert angles == sorted(angles) and angles[0] < 0.1 and angles[-1] > 1.4
    assert viewing_angle(1.2, np.deg2rad(30.0)) > viewing_angle(1.2, 0.0) + 0.3
    # A bus is long: a box that is a car side-on is a bus still well turned.
    assert viewing_angle(3.0, 0.0, (12.0, 2.55, 3.1)) < viewing_angle(3.0, 0.0) - 0.3


def _road_seen(course_deg: float, wide_m: float, drop_m: float, pitch_deg: float) -> np.ndarray:
    """Which pixels are a straight road through the point 15 m ahead, by projection."""
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    across, away = ground_point(columns, rows, drop_m, FOCAL, np.deg2rad(pitch_deg), CENTRE)
    course = np.deg2rad(course_deg)
    off_line = np.abs(-(across - 0.0) * np.sin(course) + (away - 15.0) * np.cos(course))
    seen: np.ndarray = (off_line < wide_m / 2.0) & (away < 400.0)
    return seen


def test_a_road_runs_where_it_is_longest_over_the_ground_not_the_picture() -> None:
    """A road going away from a camera is a wedge wider in the picture than
    it is long, and still runs away: its length is taken over the ground.
    A road at an angle is followed at that angle, less exactly the nearer
    it runs across a frame whose sides cut it short. A square has no line."""
    drop, pitch = 6.0, 20.0
    for course_deg in (90.0, 60.0, 120.0, 20.0):
        road = _road_seen(course_deg, 8.0, drop, pitch)
        # The foot: the picture of the point 15 m ahead on the road's line.
        ahead = 15.0 * np.cos(np.deg2rad(pitch)) + drop * np.sin(np.deg2rad(pitch))
        foot = (
            CENTRE[0],
            CENTRE[1]
            + FOCAL * (drop * np.cos(np.deg2rad(pitch)) - 15.0 * np.sin(np.deg2rad(pitch))) / ahead,
        )
        assert road[int(round(foot[1])), int(round(foot[0]))]
        direction = road_course(road, foot, drop, FOCAL, np.deg2rad(pitch), CENTRE)
        assert direction is not None
        course = course_on_ground(direction, *foot, ahead, FOCAL, np.deg2rad(pitch), CENTRE)
        assert course is not None
        off = (np.rad2deg(course) - course_deg + 90.0) % 180.0 - 90.0
        assert abs(off) < (8.0 if course_deg > 45.0 else 14.0), (course_deg, np.rad2deg(course))
    everywhere = np.ones((HEIGHT, WIDTH), dtype=bool)
    everywhere[: int(CENTRE[1]) + 8] = False  # ground only, short of the horizon
    assert road_course(everywhere, (CENTRE[0], 100.0), 6.0, FOCAL, 0.0, CENTRE) is None


def test_a_course_on_the_ground_moves_the_picture_along_the_direction_asked() -> None:
    """The heading found for a direction across the picture is the one whose
    motion, put through the lens again, lies along that direction."""
    pitch = np.deg2rad(25.0)
    for direction_deg in (0.0, 35.0, 90.0, 140.0):
        direction = np.deg2rad(direction_deg)
        course = course_on_ground(direction, 200.0, 90.0, 18.0, FOCAL, pitch, CENTRE)
        assert course is not None
        vx, vy = image_velocity(200.0, 90.0, 18.0, 5.0, course, FOCAL, pitch, CENTRE)
        assert abs(vx * np.sin(direction) - vy * np.cos(direction)) < 1e-6 * np.hypot(vx, vy)


class _OneView(VehicleViewEstimator):
    """A reader that sees the scene's one car, and the end of it it is told to."""

    def __init__(self, front: float, rear: float) -> None:
        """Keep the two scores to return."""
        self.front, self.rear = front, rear

    def estimate(self, image: np.ndarray, vehicles: np.ndarray) -> list[VehicleView]:
        """The car's box with the scores given."""
        rows, columns = np.nonzero(vehicles)
        box = (
            int(columns.min()),
            int(rows.min()),
            int(columns.max() - columns.min() + 1),
            int(rows.max() - rows.min() + 1),
        )
        return [VehicleView(box, self.front, self.rear, np.zeros((0, 5), dtype=np.float32))]


def _on_a_road(
    reader: VehicleViewEstimator | None = None,
) -> tuple[np.ndarray, SharedDepthProvider]:
    """A car low in the frame on a road that runs up it, pavement either side."""
    image = np.full((HEIGHT, WIDTH, 3), ROAD, dtype=np.uint8)
    car = (slice(80, 100), slice(140, 180))
    image[car] = 200
    labels = np.full((HEIGHT, WIDTH), int(SceneClass.PAVEMENT), dtype=np.uint8)
    labels[:, 120:200] = int(SceneClass.ROAD)
    labels[car] = int(SceneClass.VEHICLE)
    provider = SharedDepthProvider(
        _Flat(),
        depth_range_m=(DISTANCE - 0.001, DISTANCE + 0.001),
        labels=_Named(labels),
        vehicles=reader,
    )
    return image, provider


def test_a_vehicle_follows_its_road_whatever_its_box_says() -> None:
    """The scene's car is a box twice as wide as high, side-on by its shape
    and across the view on open ground. On a road that runs away from the
    camera it runs away with it: a car sliding sideways down a lane is
    what no road has."""
    image, open_ground = _scene()
    vx, vy = _velocity(_motion(open_ground), image)
    assert abs(vx) > 20.0 * abs(vy)
    image, provider = _on_a_road()
    for seed in range(6):
        vx, vy = _velocity(_motion(provider), image, seed)
        assert abs(vy) > 5.0 and abs(vx) < 0.05 * abs(vy), (seed, vx, vy)


def test_a_vehicle_goes_the_way_its_lamps_say() -> None:
    """One whose rear the reader sees is going away, which below the horizon
    of a level camera is up the frame; one whose front it sees is coming;
    and one it could not read goes either way."""
    for front, rear, up in ((0.0, 0.8, True), (0.8, 0.0, False)):
        image, provider = _on_a_road(_OneView(front, rear))
        for seed in range(6):
            assert (_velocity(_motion(provider), image, seed)[1] < 0.0) == up
    image, provider = _on_a_road(_OneView(0.0, 0.0))
    assert len({_velocity(_motion(provider), image, seed)[1] < 0.0 for seed in range(12)}) == 2


# ----------------------------------------------------------------- what is in front, and the grain


class _Pole(DepthEstimator):
    """Everything half way out, but for a strip of columns nearer or level with it."""

    def __init__(self, nearer: bool) -> None:
        """Keep whether the strip stands nearer."""
        self.nearer = nearer

    def estimate(self, image: np.ndarray) -> np.ndarray:
        """Half way everywhere; a quarter of the way in the strip, if it is nearer."""
        depth = np.full(image.shape[:2], 0.5, dtype=np.float32)
        if self.nearer:
            depth[:, 190:194] = 0.25
        return depth


def test_what_stands_nearer_than_a_mover_stays_in_front_of_it() -> None:
    """A pole between the camera and a passing car is in front of its smear
    as it is in front of the car, and lends none of its colour to the road
    filled in behind the car. A pole no nearer than the car is passed over:
    nothing says it is in front."""

    def after(nearer: bool) -> tuple[np.ndarray, np.ndarray]:
        image = np.full((HEIGHT, WIDTH, 3), ROAD, dtype=np.uint8)
        image[CAR] = 200
        image[30:90, 190:194] = (20, 20, 20)
        labels = np.full((HEIGHT, WIDTH), int(SceneClass.ROAD), dtype=np.uint8)
        labels[CAR] = int(SceneClass.VEHICLE)
        labels[30:90, 190:194] = int(SceneClass.POLE)
        provider = SharedDepthProvider(
            _Pole(nearer), depth_range_m=(10.0, 30.0), labels=_Named(labels)
        )
        transform = _motion(provider, exposure_time_range_s=(0.2, 0.2))
        return image, transform(image=image)["image"]

    image, out = after(nearer=True)
    assert np.abs(out[55:65, 191:193].astype(int) - image[55:65, 191:193]).max() <= 2
    assert out[60, 186, 1] > ROAD + 5, "the smear did not reach the pole"
    image, out = after(nearer=False)
    assert out[60, 191, 1] > 20 + 5


def test_what_is_in_front_lends_nothing_to_what_is_filled_in() -> None:
    region = np.full((40, 60, 3), 0.2, dtype=np.float32)
    region[:, 30:34] = 1.0
    hole = np.zeros((40, 60), dtype=bool)
    hole[10:30, 15:30] = True
    front = np.zeros((40, 60), dtype=bool)
    front[:, 30:34] = True
    assert fill_behind(region, hole, 4.0)[20, 28, 0] > 0.3
    filled = fill_behind(region, hole, 4.0, front)
    assert filled[20, 28, 0] == pytest.approx(0.2, abs=0.01)
    assert np.array_equal(filled[:, 30:34], region[:, 30:34])


def test_a_frame_s_grain_is_measured_apart_from_its_texture() -> None:
    """Pure noise is measured as what it is, to a tenth; one grain in three
    channels is told from three; and a clean frame of sharp texture, which
    has as much fine detail as a noisy one, is measured as nearly clean."""
    rng = np.random.default_rng(0)
    root = (0.4 + 0.03 * rng.standard_normal((240, 320, 3))).astype(np.float32)
    levels, shared = grain_levels(root)
    assert levels[:, 2] == pytest.approx(0.03, rel=0.1) and shared < 0.05
    same = np.repeat(root[..., :1], 3, axis=-1)
    assert grain_levels(same)[1] > 0.95
    # Texture: stripes six pixels wide, and a smooth half beside them.
    clean = np.full((240, 320, 3), 0.4, dtype=np.float32)
    clean[:, :160] += 0.15 * np.sign(np.sin(np.arange(160) * np.pi / 6.0))[None, :, None]
    assert float(np.median(grain_levels(clean)[0])) < 0.002


def _fine_spread(image: np.ndarray, where: tuple[slice, slice]) -> float:
    """How much pixel-to-pixel detail a patch of the green channel has."""
    patch = image[where][..., 1].astype(np.float32)
    return float((patch[:-1, :-1] - patch[:-1, 1:] - patch[1:, :-1] + patch[1:, 1:]).std())


def test_a_smear_keeps_the_grain_of_a_noisy_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A night frame comes with its sensor's noise, and the noise of a real
    exposure lies over the smear as over everything else. Averaged away
    with the mover, it leaves a clean patch in a grainy picture, which is
    what tells a pasted smear from a photographed one."""
    image, provider = _scene()
    rng = np.random.default_rng(1)
    noisy = np.clip(image + rng.normal(0.0, 9.0, image.shape), 0, 255).astype(np.uint8)
    transform = _motion(provider, exposure_time_range_s=(0.2, 0.2))
    smear, far = (slice(52, 68), slice(135, 185)), (slice(90, 118), slice(20, 300))
    out = transform(image=noisy)["image"]
    assert _fine_spread(out, smear) == pytest.approx(_fine_spread(noisy, far), rel=0.25)
    assert np.array_equal(out[far], noisy[far])
    monkeypatch.setattr(motion_module, "restore_grain", lambda *arguments: None)
    transform.set_random_seed(0)
    bare = transform(image=noisy)["image"]
    assert _fine_spread(bare, smear) < 0.5 * _fine_spread(noisy, far)
    # A clean frame's smear is left clean.
    transform.set_random_seed(0)
    clean = transform(image=image)["image"]
    assert _fine_spread(clean, smear) < 0.5


def test_the_filter_takes_an_edge_between_brighter_and_darker_for_motion() -> None:
    """Where the new frame is brighter than the old on one side of a line
    and darker on the other, the two differences average to nothing across
    it. A detector that averaged them as they are would call the line
    still and keep the old picture along it: the outline that a mover
    leaves at every place it has been."""
    state = np.full((20, 40, 3), 0.25, dtype=np.float32)
    frame = state.copy()
    frame[:, :20] = 0.6
    frame[:, 20:] = 0.05
    out = motion_module._temporal_filter([frame], state, 0.9, 0.08)
    assert np.abs(out - frame).max() < 0.01
