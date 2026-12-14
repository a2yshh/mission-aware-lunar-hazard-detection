"""Run an analysis and export its reproducible artifacts."""
import argparse
from pathlib import Path
import sys

from .demo import demo_scene, demo_settings
from .exports import write_exports
from .inputs import INPUT_ERRORS, load_config
from .learned import download_checkpoint
from .pipeline import assess


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run the deterministic offline demonstration")
    demo.add_argument("--output", required=True, type=Path)
    analyze = sub.add_parser("analyze", help="Read a YAML scene and settings")
    analyze.add_argument("--output", required=True, type=Path)
    analyze.add_argument("--config", required=True, type=Path)
    fetch = sub.add_parser("download-model", help="Explicitly download and verify the optional lunar model")
    fetch.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    args = parser.parse_args(argv)
    try:
        if args.command == "download-model":
            download_checkpoint(args.weights)
            print(f"Verified lunar checkpoint at {args.weights}")
            return 0
        scene, settings = (demo_scene(), demo_settings()) if args.command == "demo" else load_config(args.config)
        analysis = assess(scene, settings)
        write_exports(analysis, args.output)
    except INPUT_ERRORS as error:
        print(f"Assessment error: {error}", file=sys.stderr)
        return 2
    report = analysis.report
    print(f"{scene.grid.scene_id} | {report['assessment_mode']} | {report['outcome']}")
    print(f"{report['eligible_count']} eligible / {len(report['candidates'])} candidates; "
          f"{len(report['rankings'][settings.mission])} ranked footprints for {settings.mission}")
    print(f"Exports: {args.output.resolve()}")
    if scene.detector_error:
        print(f"Detector failed: {scene.detector_error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
