"""Encode artifact-only IEEE-754 values without changing scorer numerical inputs."""

import math

ENCODING = "ieee754_nonfinite_strings_v1"


def encode(value, path="$", nonfinite=None):
    if nonfinite is None:
        nonfinite = []
    if isinstance(value, float) and not math.isfinite(value):
        label = "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        nonfinite.append({"path": path, "value": label})
        return label
    if isinstance(value, dict):
        return {k: encode(v, path + "." + str(k), nonfinite) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v, path + "[" + str(i) + "]", nonfinite) for i, v in enumerate(value)]
    return value


def scorer_type(base, encoding):
    """Opt-in local subclass: never monkey-patch the shared Diana scorer class."""
    if encoding is None:
        return base
    if encoding != ENCODING:
        raise ValueError("Unsupported evidence encoding")

    class ArtifactScorer(base):
        @staticmethod
        def _save(response, name, value):
            paths = []
            safe = encode(value, nonfinite=paths)
            base._save(response, name, safe)
            if paths:
                base._save(
                    response,
                    name + ".nonfinite.json",
                    {
                        "encoding": ENCODING,
                        "values": paths,
                    },
                )

    return ArtifactScorer
