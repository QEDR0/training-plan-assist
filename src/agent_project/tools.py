"""Access to the example training profile and exercise catalogue."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class SearchExercisesArgs(BaseModel):
    """Filter by available equipment and optionally by movement or muscle.

    An empty equipment list means bodyweight exercises only. Skip it to search
    without an equipment restriction. Equipment requirements must all be met.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    available_equipment: list[str] | None = Field(default=None, max_length=50)
    movement_pattern: str | None = Field(default=None, min_length=1, max_length=80)
    muscle: str | None = Field(default=None, min_length=1, max_length=80)
    muscle_scope: Literal["primary", "secondary", "any"] = "primary"


def _read_json(filename: str, expected_type: type) -> Any:
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, expected_type):
        raise ValueError("Unexpected data format")
    return data


def get_profile() -> dict[str, Any]:
    """Return the fictional example profile. No user supplied path is accepted."""
    try:
        profile = _read_json("example_profile.json", dict)
    except (OSError, ValueError):
        return {"status": "error", "error": "profile_unavailable"}
    return {"status": "success", "profile": profile}


def search_exercises(
    available_equipment: list[str] | None = None,
    movement_pattern: str | None = None,
    muscle: str | None = None,
    muscle_scope: Literal["primary", "secondary", "any"] = "primary",
) -> dict[str, Any]:
    """Search the local catalogue, an empty result is a successful search."""
    try:
        args = SearchExercisesArgs(
            available_equipment=available_equipment,
            movement_pattern=movement_pattern,
            muscle=muscle,
            muscle_scope=muscle_scope,
        )
    except ValidationError:
        return {"status": "error", "error": "invalid_arguments"}

    try:
        exercises = _read_json("exercise_list.json", list)
        if any(
            not isinstance(exercise, dict)
            or not isinstance(exercise.get("required_equipment"), list)
            or not isinstance(exercise.get("primary_muscles"), list)
            or not isinstance(exercise.get("secondary_muscles"), list)
            or not isinstance(exercise.get("movement_pattern"), str)
            or any(not isinstance(item, str) for item in exercise["required_equipment"])
            or any(not isinstance(item, str) for item in exercise["primary_muscles"])
            or any(not isinstance(item, str) for item in exercise["secondary_muscles"])
            for exercise in exercises
        ):
            raise ValueError("Unexpected exercise format")
    except (OSError, ValueError):
        return {"status": "error", "error": "catalogue_unavailable"}

    available = (
        set(args.available_equipment) if args.available_equipment is not None else None
    )
    matches = []
    for exercise in exercises:
        if (
            available is not None
            and not set(exercise["required_equipment"]) <= available
        ):
            continue
        if (
            args.movement_pattern
            and exercise["movement_pattern"] != args.movement_pattern
        ):
            continue
        if args.muscle:
            muscles = []
            if args.muscle_scope in ("primary", "any"):
                muscles.extend(exercise["primary_muscles"])
            if args.muscle_scope in ("secondary", "any"):
                muscles.extend(exercise["secondary_muscles"])
            if args.muscle not in muscles:
                continue
        matches.append(exercise)
    return {"status": "success", "count": len(matches), "exercises": matches}
