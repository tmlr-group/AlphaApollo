"""Export structured NCU data using the unchanged upstream skill helpers.

The operator supplies pinned helper and NVIDIA Python API paths. No CLI text
parsing or model-generated parser code is used. Missing hardware metrics stay
missing; this adapter does not reinterpret B200 metrics as A100 measurements.
"""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import importlib
import json
import sys
from pathlib import Path


def export(report_path, output, helpers, api):
    sys.path.insert(0, str(api))
    sys.path.insert(0, str(helpers))
    ncu_report = importlib.import_module("ncu_report")
    upstream = importlib.import_module("ncu_utils")
    report = ncu_report.load_report(str(report_path))
    archive = output.parent / "analysis"
    archive.mkdir(exist_ok=True)
    actions = []
    for ri in range(report.num_ranges()):
        rng = report.range_by_idx(ri)
        for ai in range(rng.num_actions()):
            action = rng.action_by_idx(ai)
            index = len(actions)
            path = archive / f"metrics_all_{index}.json"
            upstream.dump_all_metrics(action, path)
            metrics = {
                row["name"]: {k: v for k, v in row.items() if k != "name"}
                for row in json.loads(path.read_text())
            }
            rules = None
            rule_error = None
            try:
                rules = action.rule_results_as_dicts()
            except Exception as exc:
                rule_error = str(exc)
            actions.append(
                {
                    "index": index,
                    "range": ri,
                    "action": ai,
                    "name": action.name(),
                    "metrics": metrics,
                    "rules": rules,
                    "rule_error": rule_error,
                }
            )
    data = {
        "parser": "NVIDIA ncu_report Python API + upstream ncu_utils.dump_all_metrics",
        "key_metric_names": upstream.B200_KEY_METRICS,
        "actions": actions,
    }
    output.write_text(json.dumps(data, default=str))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--api", type=Path, required=True)
    args = parser.parse_args()
    export(args.report, args.output, args.helpers, args.api)


if __name__ == "__main__":
    main()
