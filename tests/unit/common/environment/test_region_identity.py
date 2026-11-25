# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Fresh-context region identification: option validation and answer parsing."""

import pytest

from alphaapollo.domains.robotics.environment.region_identity import (
    RegionIdentifier,
    parse_region_labels,
)


def test_labels_are_parsed_from_a_fenced_json_answer():
    text = '```json\n{"regions": [{"id": 2, "label": "3"}, {"id": 12, "label": "1"}]}\n```'

    assert parse_region_labels(text) == {2: "3", 12: "1"}


@pytest.mark.parametrize("text", ["", "no json here", '{"regions": "x"}', '{"regions": []}'])
def test_unusable_answers_yield_no_labels(text):
    assert parse_region_labels(text) is None


def test_options_name_the_key_variable_never_the_key(monkeypatch):
    identifier = RegionIdentifier.from_options(
        {"base_url": "http://127.0.0.1:1/v1", "model": "m", "api_key_env": "UNSET_KEY_VAR"}
    )
    monkeypatch.delenv("UNSET_KEY_VAR", raising=False)

    assert identifier("aGk=") is None  # no key, no request
    with pytest.raises(ValueError):
        RegionIdentifier.from_options({"base_url": "u", "model": "m", "api_key": "secret"})
