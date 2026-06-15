"""Tests for medical_training_projection — token trimming and validity for medical tool tags."""
import pytest


def test_med_search_extracted_correctly():
    """Projection extracts <med_search> content and sets valid=1."""
    medical_training_projection = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.projection",
        reason="projection not yet implemented"
    ).medical_training_projection
    results, valids = medical_training_projection(["<med_search>myocardial infarction</med_search>"])
    assert results == ["<med_search>myocardial infarction</med_search>"]
    assert valids == [1]


def test_drug_kb_extracted_correctly():
    """Projection extracts <drug_kb> content and sets valid=1."""
    medical_training_projection = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.projection",
        reason="projection not yet implemented"
    ).medical_training_projection
    results, valids = medical_training_projection(["<drug_kb>warfarin</drug_kb>"])
    assert results == ["<drug_kb>warfarin</drug_kb>"]
    assert valids == [1]


def test_answer_has_priority_over_tool_tag():
    """<answer> tag takes priority; action with both tool and answer -> valid=0, answer extracted."""
    medical_training_projection = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.projection",
        reason="projection not yet implemented"
    ).medical_training_projection
    results, valids = medical_training_projection(["<med_search>query</med_search><answer>A</answer>"])
    assert results == ["<answer>A</answer>"]
    assert valids == [0]


def test_no_tag_returns_empty_invalid():
    """Action with no tool tag and no answer tag -> empty string, valid=0."""
    medical_training_projection = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.projection",
        reason="projection not yet implemented"
    ).medical_training_projection
    results, valids = medical_training_projection(["no tags here"])
    assert results == [""]
    assert valids == [0]


def test_multiple_tool_tags_invalid():
    """Action with two <med_search> tags -> valid=0."""
    medical_training_projection = pytest.importorskip(
        "alphaapollo.core.environments.medical_training.projection",
        reason="projection not yet implemented"
    ).medical_training_projection
    results, valids = medical_training_projection(["<med_search>q1</med_search><med_search>q2</med_search>"])
    assert valids == [0]
