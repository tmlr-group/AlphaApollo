# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CLI entry point for the alphaapollo context management tool.

Usage:
    # Generate all configured agent entry files (CLAUDE.md, AGENTS.md):
    alphaapollo-context generate

    # Generate only CLAUDE.md for Claude Code:
    alphaapollo-context generate --target claude

    # Generate only AGENTS.md for OpenAI Codex:
    alphaapollo-context generate --target codex

    # Or use the module form (no install required):
    python -m alphaapollo.core.tools.context generate
    python -m alphaapollo.core.tools.context generate --target claude
"""
from __future__ import annotations

import argparse
import logging
import sys


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for alphaapollo-context."""
    parser = argparse.ArgumentParser(
        prog="alphaapollo-context",
        description="Generate cross-agent documentation context files from .agent-context/CONTEXT.md.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging output.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate agent entry files (CLAUDE.md, AGENTS.md) from .agent-context/CONTEXT.md.",
    )
    generate_parser.add_argument(
        "--target",
        choices=["claude", "codex"],
        default=None,
        metavar="{claude,codex}",
        help="Generate only the specified agent's entry file. Omit to generate all configured targets.",
    )
    generate_parser.add_argument(
        "--context-path",
        default=None,
        metavar="PATH",
        help="Path to the source CONTEXT.md file. Defaults to .agent-context/CONTEXT.md.",
    )
    generate_parser.add_argument(
        "--project-root",
        default=None,
        metavar="DIR",
        help="Project root directory. Defaults to the current working directory.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the alphaapollo-context CLI tool.

    Args:
        argv: Argument list. Defaults to sys.argv[1:] when None.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "generate":
        try:
            from alphaapollo.core.tools.context.core import ContextGenerator

            generator = ContextGenerator(
                context_path=args.context_path,
                project_root=args.project_root,
            )
            generator.generate(target=args.target)
            if args.target:
                print(f"✓ Generated entry file for target: {args.target}")
            else:
                print("✓ Generated all configured agent entry files.")
            return 0
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            print("Create .agent-context/CONTEXT.md first, then run this command again.", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            print(f"Error during generation: {exc}", file=sys.stderr)
            if args.verbose:
                import traceback

                traceback.print_exc()
            return 1

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
