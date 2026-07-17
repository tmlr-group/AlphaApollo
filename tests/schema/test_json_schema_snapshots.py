from alphaapollo.schema.export import check_snapshots


def test_minimum_json_schema_snapshots_are_current() -> None:
    assert check_snapshots() == []
