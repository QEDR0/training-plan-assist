"""Local weekly plans and validation."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PLANS_DIR = Path(__file__).resolve().parents[2] / "data" / "training_plans"


class PlanExercise(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=100)
    sets: int = Field(ge=1, le=10)
    reps: str = Field(min_length=1, max_length=30)


class TrainingDay(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    day: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    exercises: list[PlanExercise] = Field(min_length=1, max_length=12)


class WeeklyPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}$")
    days: list[TrainingDay] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def unique_days(self):
        days = [day.day for day in self.days]
        if len(days) != len(set(days)):
            raise ValueError("Training days must be unique")
        return self


class PlanNameArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,49}$")


def list_plans() -> dict:
    """List saved plan names without opening or changing them."""
    try:
        if not PLANS_DIR.exists():
            return {"status": "success", "plans": []}
        names = sorted(path.stem for path in PLANS_DIR.glob("*.json") if path.is_file())
    except OSError:
        return {"status": "error", "error": "list_failed"}
    return {"status": "success", "plans": names}


def read_plan(name: str) -> dict:
    """Read a saved plan by name."""
    try:
        name = PlanNameArgs(name=name).name
    except ValidationError:
        return {"status": "error", "error": "invalid_arguments"}
    try:
        with (PLANS_DIR / f"{name}.json").open(encoding="utf-8") as file:
            plan = WeeklyPlan.model_validate_json(file.read())
    except FileNotFoundError:
        return {"status": "error", "error": "not_found"}
    except (OSError, ValidationError, UnicodeError):
        return {"status": "error", "error": "read_failed"}
    if plan.name != name:
        return {"status": "error", "error": "read_failed"}
    return {"status": "success", "plan": plan.model_dump()}


def save_plan(name: str, days: list[dict]) -> dict:
    try:
        plan = WeeklyPlan.model_validate({"name": name, "days": days})
    except ValidationError:
        return {"status": "error", "error": "invalid_arguments"}
    try:
        PLANS_DIR.mkdir(parents=True, exist_ok=True)
        with (PLANS_DIR / f"{plan.name}.json").open("x", encoding="utf-8") as file:
            json.dump(plan.model_dump(), file, indent=2, ensure_ascii=False)
            file.write("\n")
    except FileExistsError:
        return {"status": "error", "error": "already_exists"}
    except OSError:
        return {"status": "error", "error": "write_failed"}
    return {"status": "success", "name": plan.name}


def delete_plan(name: str, *, confirmed: bool = False) -> dict:
    """Delete a plan only when the application has confirmed the action."""
    try:
        name = PlanNameArgs(name=name).name
    except ValidationError:
        return {"status": "error", "error": "invalid_arguments"}
    if confirmed is not True:
        return {"status": "error", "error": "confirmation_required"}
    try:
        (PLANS_DIR / f"{name}.json").unlink()
    except FileNotFoundError:
        return {"status": "error", "error": "not_found"}
    except OSError:
        return {"status": "error", "error": "delete_failed"}
    return {"status": "success", "name": name}
