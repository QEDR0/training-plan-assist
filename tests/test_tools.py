from agent_project.tools import get_profile, search_exercises


def test_profile_and_equipment_filter() -> None:
    profile = get_profile()["profile"]
    result = search_exercises(
        available_equipment=profile["available_equipment"],
        movement_pattern="horizontal_push",
    )
    names = {exercise["name"] for exercise in result["exercises"]}
    assert "Dumbbell Flat Bench Press" in names
    assert "Barbell Flat Bench Press" not in names
    assert "Push-Up" in names


def test_empty_equipment_and_no_matches() -> None:
    result = search_exercises(available_equipment=[], muscle="quadriceps")
    assert "Bodyweight Squat" in {exercise["name"] for exercise in result["exercises"]}
    assert all(not exercise["required_equipment"] for exercise in result["exercises"])
    assert search_exercises(movement_pattern="unknown")["exercises"] == []


def test_invalid_args_and_missing_data(monkeypatch, tmp_path) -> None:
    assert search_exercises(available_equipment="dumbbells")["error"] == (
        "invalid_arguments"
    )
    monkeypatch.setattr("agent_project.tools.DATA_DIR", tmp_path)
    assert get_profile()["error"] == "profile_unavailable"
    assert search_exercises()["error"] == "catalogue_unavailable"


