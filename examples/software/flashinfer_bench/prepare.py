"""Prepare once; execute the emitted recipe with the normal Workflow runner."""

import argparse

from alphaapollo.workflows.prepare_flashinfer import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(prepare(args.config, args.output))
