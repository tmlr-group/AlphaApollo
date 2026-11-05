"""Compatibility command for the canonical installed OpenPI launcher."""

from alphaapollo.domains.robotics.policy.serving.openpi.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
