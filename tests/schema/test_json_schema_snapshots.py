from importlib.resources import files

from alphaapollo.schema.export import check_snapshots


def test_minimum_json_schema_snapshots_are_current() -> None:
    assert check_snapshots() == []


def test_all_schema_snapshots_are_package_resources() -> None:
    resources = files("alphaapollo.schema").joinpath("json")
    names = sorted(item.name for item in resources.iterdir() if item.name.endswith(".json"))
    assert names == [
        "artifact.json",
        "candidate_submission.json",
        "inference_capture_record.json",
        "problem_spec.json",
        "solution_package.json",
        "tool_call_record.json",
        "trajectory_event.json",
        "verification_report.json",
    ]
