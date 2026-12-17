"""Command line: `ragpat eval` scores patterns, `ragpat report` writes the README table.

Examples:
    ragpat eval --pattern all --input-price 0.8 --output-price 4.0
    ragpat eval --pattern simple --fake        # offline smoke test, writes to results/fake/
    ragpat build-index --upload               # build JSON artefacts with Bedrock and push them to S3
    ragpat report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragpat.config import Settings
from ragpat.dataset import load_golden
from ragpat.evaluate import evaluate, result_document
from ragpat.pipeline import PATTERNS, build_components, make_pattern
from ragpat.report import write_report


def cmd_eval(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    if args.fake:
        from ragpat.testing import FakeChatModel, fake_embeddings

        llm, embeddings, model_name = FakeChatModel(), fake_embeddings(), "fake"
        out_dir = Path(args.out) / "fake"
    else:
        from ragpat.models import bedrock_chat, bedrock_embeddings

        llm, embeddings, model_name = bedrock_chat(settings), bedrock_embeddings(settings), settings.chat_model
        out_dir = Path(args.out)

    from ragpat.index import load_local_artefacts

    artefacts = load_local_artefacts(settings.local_index_dir) if not args.fake else None
    components = build_components(settings, llm, embeddings, **(artefacts or {}))
    questions = load_golden(args.golden)
    if args.limit:
        questions = questions[: args.limit]
    prices = {"input": args.input_price, "output": args.output_price}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in PATTERNS if args.pattern == "all" else [args.pattern]:
        rows = evaluate(make_pattern(name, components, settings), questions, args.input_price, args.output_price)
        doc = result_document(name, model_name, rows, args.fake, prices)
        (out_dir / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(name, json.dumps(doc["summary"]))


def cmd_build_index(args: argparse.Namespace) -> None:
    from ragpat.index import build_index, upload_artefacts
    from ragpat.models import bedrock_chat, bedrock_embeddings

    settings = Settings.from_env()
    folder = build_index(settings, bedrock_chat(settings), bedrock_embeddings(settings), settings.local_index_dir)
    print(f"built index in {folder}")
    if args.upload:
        if not settings.artefact_bucket:
            raise SystemExit("set ARTEFACT_BUCKET to upload")
        import boto3

        keys = upload_artefacts(boto3.client("s3"), settings.artefact_bucket, settings.artefact_prefix, folder)
        print("uploaded", *keys)


def cmd_report(args: argparse.Namespace) -> None:
    print(write_report(args.results, args.readme))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ragpat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    e = sub.add_parser("eval", help="run patterns over the golden set")
    e.add_argument("--pattern", choices=[*PATTERNS, "all"], default="all")
    e.add_argument("--golden", default="data/golden.jsonl")
    e.add_argument("--out", default="results")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--input-price", type=float, default=0.0, help="USD per million input tokens")
    e.add_argument("--output-price", type=float, default=0.0, help="USD per million output tokens")
    e.add_argument("--fake", action="store_true", help="offline fake models; results go to results/fake/")
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("build-index", help="chunk, embed and extract the graph with Bedrock; save as JSON")
    b.add_argument("--upload", action="store_true", help="also upload the artefacts to ARTEFACT_BUCKET")
    b.set_defaults(func=cmd_build_index)

    r = sub.add_parser("report", help="write the results table into the README")
    r.add_argument("--results", default="results")
    r.add_argument("--readme", default="README.md")
    r.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
