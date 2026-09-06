# Committed RoboCasa365 snapshot

`robocasa365_target50.jsonl` (+ `.meta.json` sidecar) is generated inside the
robocasa robotics runtime by
`python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot`
and committed here as package data. Until the full default sweep is
regenerated on the pinned checkout, this directory intentionally holds no
snapshot rows; `prepare_robocasa --data-source` carries a locally generated
file meanwhile. See `../UPSTREAM.md` for pins, protocol, and the asset story.
