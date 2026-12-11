"""Training-free Chapter 4 pilot. All geometry and predictions are pre-action inputs.

Coordinates are Habitat world metres, headings are degrees in one shared convention.
An instance is local to one episode, category and floor. No method emits a STOP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from statistics import median
from typing import Iterable, Optional


Point = tuple[float, float, float]


class Cue(str, Enum):
    UNKNOWN = "unknown"
    WEAK = "weak"
    ACCEPT = "accept"
    REJECT = "reject"


def _unit(value: float) -> bool:
    return 0 <= value <= 1 and math.isfinite(value)


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


@dataclass(frozen=True)
class ViewObservation:
    """One joined detection/review event, committed once per instance and frame.

    camera_heading measures framing. object_bearing measures the direction from
    object to camera, so turning on the spot is distinct from walking around it.
    INVALID depth, a missing service reply and an unattempted review do not
    create a rejection. REJECT requires an explicit, usable negative judgement.
    anchor is a robust world point from valid depth belonging to the mask.
    """
    frame: int
    cue: Cue
    camera_heading: float
    quality: float
    anchor: Optional[Point] = None
    object_bearing: Optional[float] = None
    range_m: Optional[float] = None

    def __post_init__(self):
        if self.frame < 0 or not isinstance(self.cue, Cue):
            raise ValueError("expected a nonnegative frame and an explicit Cue")
        if not math.isfinite(self.camera_heading) or not _unit(self.quality):
            raise ValueError("invalid heading or geometric quality")
        if self.anchor is not None and (len(self.anchor) != 3 or not all(map(math.isfinite, self.anchor))):
            raise ValueError("invalid world point")
        if self.object_bearing is not None and not math.isfinite(self.object_bearing):
            raise ValueError("invalid object-to-camera bearing")
        if self.range_m is not None and (not math.isfinite(self.range_m) or self.range_m <= 0):
            raise ValueError("invalid camera-to-object range")


@dataclass(frozen=True)
class Grouping:
    """Engineering starting values; group parameters must be locked before evaluation."""
    angle_deg: float = 20
    range_ratio: float = 1.3

    def __post_init__(self):
        if not 0 < self.angle_deg <= 180 or not 1 <= self.range_ratio < math.inf:
            raise ValueError("invalid grouping tolerances")

    def matches(self, first: ViewObservation, later: ViewObservation) -> bool:
        if _angle_gap(first.camera_heading, later.camera_heading) > self.angle_deg:
            return False
        if first.object_bearing is not None and later.object_bearing is not None:
            if _angle_gap(first.object_bearing, later.object_bearing) > self.angle_deg:
                return False
        if first.range_m is not None and later.range_m is not None:
            if max(first.range_m, later.range_m) / min(first.range_m, later.range_m) > self.range_ratio:
                return False
        return True


@dataclass
class InstanceEvidence:
    instance_id: str
    category: str
    floor: str
    grouping: Grouping = field(default_factory=Grouping)
    _frames: dict[int, ViewObservation] = field(default_factory=dict, init=False, repr=False)
    _groups: list[list[ViewObservation]] = field(default_factory=list, init=False, repr=False)

    def add(self, observation: ViewObservation) -> None:
        previous = self._frames.get(observation.frame)
        if previous is not None:
            if previous != observation:
                raise ValueError("join service outputs before committing this instance/frame")
            return
        if self._frames and observation.frame < next(reversed(self._frames)):
            raise ValueError("commit observations in simulator time order")
        self._frames[observation.frame] = observation
        if observation.cue == Cue.UNKNOWN or observation.quality == 0:
            return
        # A fixed first observation prevents a repeated sequence of tiny turns
        # from gradually merging a full orbit into one group.
        for group in self._groups:
            if self.grouping.matches(group[0], observation):
                group.append(observation)
                return
        self._groups.append([observation])

    @property
    def source_frames(self) -> tuple[int, ...]:
        return tuple(self._frames)

    def representatives(self) -> tuple[ViewObservation, ...]:
        return tuple(max(group, key=lambda v: (v.quality, -v.frame)) for group in self._groups)

    def status(self) -> str:
        groups = []
        for group in self._groups:
            labels = {v.cue for v in group}
            if Cue.REJECT in labels and Cue.ACCEPT in labels:
                return "conflicting"
            groups.append(Cue.ACCEPT if Cue.ACCEPT in labels else
                          Cue.REJECT if Cue.REJECT in labels else Cue.WEAK)
        if Cue.REJECT in groups:
            return "rejected" if all(cue == Cue.REJECT for cue in groups) else "conflicting"
        if Cue.ACCEPT in groups:
            return "accepted"
        return "weak" if groups else "unknown"

    def anchor(self) -> Optional[Point]:
        # One support per group. A rejecting view cannot move the object centre,
        # and a high-quality depthless frame cannot erase other measured depth.
        supports = []
        for group in self._groups:
            points = [v for v in group if v.anchor is not None and v.cue in (Cue.WEAK, Cue.ACCEPT)]
            if points:
                supports.append(max(points, key=lambda v: (v.quality, -v.frame)).anchor)
        if not supports:
            return None
        return tuple(median(axis) for axis in zip(*supports))


@dataclass(frozen=True)
class Association:
    status: str
    instance_id: Optional[str] = None


def associate_instance(instances: Iterable[InstanceEvidence], category: str, floor: str,
                       point: Optional[Point], max_distance_m: float, ambiguity_gap_m: float,
                       reprojected_ids: Optional[set[str]] = None) -> Association:
    """Return matched, ambiguous, unlocalized or new without mutating any track.

    reprojected_ids can constrain matches to masks passing the caller's overlap
    test. Only the caller can initialize an independent track for a new cue.
    """
    if not (0 < max_distance_m < math.inf and 0 <= ambiguity_gap_m < math.inf):
        raise ValueError("invalid association tolerances")
    if point is None:
        return Association("unlocalized")
    if len(point) != 3 or not all(map(math.isfinite, point)):
        raise ValueError("invalid association point")
    distances = []
    for instance in instances:
        if (instance.category, instance.floor) != (category, floor):
            continue
        if reprojected_ids is not None and instance.instance_id not in reprojected_ids:
            continue
        anchor = instance.anchor()
        if anchor is not None:
            distance = math.dist(anchor, point)
            if distance <= max_distance_m:
                distances.append((distance, instance.instance_id))
    distances.sort()
    if not distances:
        return Association("new")
    if len(distances) > 1 and distances[1][0] - distances[0][0] <= ambiguity_gap_m:
        return Association("ambiguous")
    return Association("matched", distances[0][1])


class Action(str, Enum):
    APPROACH = "approach"
    REVIEW = "review"
    EXPLORE = "explore"


@dataclass(frozen=True)
class ViewPrediction:
    """Declared image-area fraction and surface novelty, predicted without a new RGB."""
    area: float
    novelty: float

    def __post_init__(self):
        if not _unit(self.area) or not _unit(self.novelty):
            raise ValueError("view features must lie in [0, 1]")

    def gain(self) -> float:
        return self.area * self.novelty


@dataclass(frozen=True)
class MotionOption:
    key: str
    action: Action
    steps: int
    reachable: Optional[bool]
    end: Optional[ViewPrediction] = None
    en_route: Optional[ViewPrediction] = None
    reserve_steps: int = 0
    turn_in_place: bool = False

    def __post_init__(self):
        if not self.key or not isinstance(self.action, Action):
            raise ValueError("invalid option identity")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must count at least one issued primitive")
        if type(self.reserve_steps) is not int or self.reserve_steps < 0:
            raise ValueError("reserve_steps must be a nonnegative integer")

    def score(self) -> float:
        # Peak opportunity along the option avoids counting adjacent views twice.
        gains = [prediction.gain() for prediction in (self.end, self.en_route) if prediction is not None]
        return max(gains, default=0.0) / self.steps


@dataclass(frozen=True)
class Decision:
    option: Optional[MotionOption]
    reason: str
    scores: dict[str, float]


def select_option(instance: InstanceEvidence, options: Iterable[MotionOption],
                  remaining_steps: int, localization_ok: bool = False) -> Decision:
    """Compare short options for one candidate. Ranking scores are not probabilities.

    The caller derives reachability, expected primitive cost (including final
    alignment), reserve for continuation and localization reliability from the
    current maps. An approach is reversible, not permission to issue STOP.
    """
    if type(remaining_steps) is not int or remaining_steps < 0:
        raise ValueError("remaining_steps must be a nonnegative integer")
    status = instance.status()
    located = instance.anchor() is not None
    valid = []
    keys = set()
    for option in options:
        if option.key in keys:
            raise ValueError("duplicate option key")
        keys.add(option.key)
        if option.reachable is not True or option.steps + option.reserve_steps > remaining_steps:
            continue
        if option.action != Action.EXPLORE:
            if status in ("unknown", "rejected"):
                continue
            if not located and not (option.action == Action.REVIEW and option.turn_in_place):
                continue
        valid.append(option)
    scores = {option.key: option.score() for option in valid}
    approaches = [option for option in valid if option.action == Action.APPROACH]
    if status == "accepted" and localization_ok and approaches:
        best = min(approaches, key=lambda option: (option.steps, -scores[option.key], option.key))
        return Decision(best, "accepted_localized", scores)
    informative = [option for option in valid if scores[option.key] > 0]
    if informative:
        priority = {Action.APPROACH: 0, Action.EXPLORE: 1, Action.REVIEW: 2}
        best = min(informative, key=lambda opt: (-scores[opt.key], opt.steps, priority[opt.action], opt.key))
        return Decision(best, "visible_novel_area_per_step", scores)
    # The caller supplies its ordinary exploration subgoal. No feasible action
    # returns None and delegates to the original budget/execution state machine.
    exploration = [option for option in valid if option.action == Action.EXPLORE]
    if exploration:
        return Decision(min(exploration, key=lambda opt: (opt.steps, opt.key)), "ordinary_exploration", scores)
    return Decision(None, "no_supported_option", scores)
