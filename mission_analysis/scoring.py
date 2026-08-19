import math


MISSION_WEIGHTS = {
    "standard": {
        "crater_safety": 0.50,
        "terrain": 0.30,
        "illumination": 0.20,
    },
    "solar_rover": {
        "crater_safety": 0.40,
        "terrain": 0.20,
        "illumination": 0.40,
    },
    "science": {
        "crater_safety": 0.40,
        "terrain": 0.40,
        "illumination": 0.20,
    },
}


def clamp(value, minimum=0.0, maximum=100.0):
    return max(minimum, min(value, maximum))


def crater_safety_score(
    candidate_x,
    candidate_y,
    candidate_radius,
    craters,
):
    """
    Calculates how safe a candidate landing location is
    based on its distance from detected craters.

    craters:
        list of dictionaries containing:
        x, y, radius
    """

    if not craters:
        return 100.0

    min_distance = float("inf")

    for crater in craters:
        dx = candidate_x - crater["x"]
        dy = candidate_y - crater["y"]

        distance = math.sqrt(dx**2 + dy**2)

        # Distance from candidate boundary to crater boundary
        clearance = distance - candidate_radius - crater["radius"]

        min_distance = min(min_distance, clearance)

    # Very close to crater → dangerous
    if min_distance <= 0:
        return 0.0

    # Safe once sufficiently far away
    safe_distance = candidate_radius * 3

    score = (min_distance / safe_distance) * 100

    return clamp(score)


def calculate_site_score(
    crater_safety,
    terrain_score,
    illumination_score,
    mission="standard",
):
    """
    Calculates final mission-aware landing score.
    """

    mission = mission.lower()

    if mission not in MISSION_WEIGHTS:
        raise ValueError(
            f"Unknown mission '{mission}'. "
            f"Choose from: {list(MISSION_WEIGHTS)}"
        )

    weights = MISSION_WEIGHTS[mission]

    score = (
        weights["crater_safety"] * crater_safety
        + weights["terrain"] * terrain_score
        + weights["illumination"] * illumination_score
    )

    return round(clamp(score), 2)