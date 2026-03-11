import argparse
from typing import List

from src.agentic_ai.workflows.research_and_build import run_research_workflow


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AgenticAI CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    research_parser = subparsers.add_parser(
        "research",
        help="Run the research workflow on a given topic.",
    )
    research_parser.add_argument("topic", type=str, help="Topic to research.")

    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)

    if args.command == "research":
        result = run_research_workflow(args.topic)
        print(result)
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

