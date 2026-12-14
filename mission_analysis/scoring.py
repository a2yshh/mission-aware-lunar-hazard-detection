"""Mission weights and scoring after hard constraints have been evaluated."""
import math

from .scene import number

MISSION_WEIGHTS = {
    "standard": {"crater_safety": .50, "terrain": .30, "illumination": .20},
    "solar_rover": {"crater_safety": .40, "terrain": .20, "illumination": .40},
    "science": {"crater_safety": .40, "terrain": .40, "illumination": .20},
}
COMPONENTS = tuple(MISSION_WEIGHTS["standard"])


def normalize_weights(weights):
    if not isinstance(weights, dict) or set(weights) != set(COMPONENTS):
        raise ValueError(f"Mission weights must include exactly {', '.join(COMPONENTS)}")
    values = {key: number(weights[key], f"{key} weight", minimum=0) for key in COMPONENTS}
    largest = max(values.values())
    if largest == 0:
        raise ValueError("Mission weight total must be positive")
    scaled = {key: value / largest for key, value in values.items()}
    total = sum(scaled.values())
    return {key: value / total for key, value in scaled.items()}


def weighted_score(scores, weights):
    values = {key: number(value, f"{key} score", minimum=0, maximum=100)
              for key, value in scores.items()}
    contributions = {key: values[key] * weight for key, weight in weights.items()}
    return math.fsum(contributions.values()), contributions


def calculate_site_score(crater_safety, terrain_score, illumination_score, mission="standard"):
    """Aggregate three validated scores. Eligibility is decided by the analysis pipeline."""
    mission = mission.lower()
    if mission not in MISSION_WEIGHTS:
        raise ValueError(f"Unknown mission {mission!r}. Choose from {list(MISSION_WEIGHTS)}")
    scores = dict(zip(COMPONENTS, (crater_safety, terrain_score, illumination_score)))
    score, _ = weighted_score(scores, normalize_weights(MISSION_WEIGHTS[mission]))
    return score
