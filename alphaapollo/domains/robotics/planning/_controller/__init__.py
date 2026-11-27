# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Internal implementation modules for the robotics episode controller facade.

Modules follow the single-episode execution pipeline:
- ``schemas``: public enums, immutable spec/evidence dataclasses, method protocols,
  and internal fault/phase state records.
- ``deadline``: POSIX wall-clock alarm ownership, model-call clock pausing, and
  wall-time budget evidence.
- ``validation``: formal reset provenance auditing, backend invariant checks,
  public DriverRequest projection, and shared backend terminal classification.
- ``phases``: interactive and decision-mode execution loops and policy ledger
  projection.
- ``runner``: ``run_robot_episode``, ``iterate_robot_episode``, reset/settling
  lifecycle, and action-capability preflight.
"""
