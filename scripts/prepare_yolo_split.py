"""Build repeatable region-disjoint Ultralytics lists from a labeled image manifest."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import yaml


def make_split(manifest, root, output, seed):
    root = root.resolve()
    groups = {}
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"image", "source_scene"} <= set(reader.fieldnames or ()):
            raise ValueError("Manifest requires image and source_scene columns")
        for row in reader:
            relative = Path(row["image"])
            group = row["source_scene"].strip()
            image = (root / relative).resolve()
            if relative.is_absolute() or not relative.parts or relative.parts[0] != "images":
                raise ValueError(f"Manifest line {reader.line_num}: path must start with images/")
            if not image.is_relative_to(root / "images") or not image.is_file():
                raise ValueError(f"Manifest line {reader.line_num}: missing or out-of-root image {image}")
            label = (root / "labels" / Path(*relative.parts[1:])).with_suffix(".txt").resolve()
            if not label.is_relative_to(root / "labels") or not label.is_file():
                raise ValueError(f"Manifest line {reader.line_num}: missing or out-of-root label {label}")
            if not group or image in seen:
                raise ValueError(f"Manifest line {reader.line_num}: empty scene ID or duplicate image")
            seen.add(image)
            groups.setdefault(group, []).append(image)
    if len(groups) < 3:
        raise ValueError("At least three distinct source scenes or regions are required")

    ordered = sorted(groups, key=lambda group: sha256(f"{seed}/{group}".encode()).hexdigest())
    holdout_count = max(1, int(len(ordered) * .15))
    split = {"train": ordered[2 * holdout_count:], "val": ordered[:holdout_count],
             "test": ordered[holdout_count:2 * holdout_count]}
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, group_ids in split.items():
        listing = output / f"{name}.txt"
        images = sorted(image.as_posix() for key in group_ids for image in groups[key])
        listing.write_text("\n".join(images) + "\n", encoding="utf-8")
        paths[name] = listing.as_posix()
    data = {"path": root.as_posix(), **paths, "names": {0: "crater"}}
    (output / "dataset.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (output / "split_provenance.yaml").write_text(
        yaml.safe_dump({"seed": seed, "scenes": split,
                        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest()}), encoding="utf-8")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    try:
        result = make_split(args.manifest, args.root, args.output, args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print({name: len(groups) for name, groups in result.items()})


if __name__ == "__main__":
    main()
