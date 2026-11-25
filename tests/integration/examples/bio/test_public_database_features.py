import numpy as np

from examples.bio.frozen_ranking.capture_database import encode_database_features


def test_public_database_features_exclude_outcomes_and_retain_provider_status() -> None:
    tables = {
        "pubmed": [
            {
                "status": "matched",
                "records": [
                    {"title": "Perturb-HD"},
                    {"title": "Example cell-line resource"},
                ],
            },
            {"status": "unavailable"},
            {"status": "unavailable"},
        ],
        "go": [
            {"status": "unavailable"},
            {"status": "unavailable"},
            {"status": "no_match", "records": []},
        ],
    }
    features, available, names, excluded = encode_database_features(
        ["A", "B", "C"], tables, {"n_features": 8, "alternate_sign": False}
    )
    assert excluded == 1
    assert names[8:] == [
        "has_curated_record:pubmed",
        "has_curated_record:go",
        "log1p_curated_record_count:pubmed",
        "log1p_curated_record_count:go",
        "provider_unavailable:pubmed",
        "provider_unavailable:go",
    ]
    np.testing.assert_array_equal(available, [True, False, True])
    np.testing.assert_allclose(
        features[:, 8:], [[1, 0, np.log(2), 0, 0, 1], [0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 0]]
    )
