"""Native OpenCLIP training with project CSV conventions and optional MC dropout."""

import argparse
import json
import logging
from pathlib import Path
import re
import sys
from unittest.mock import patch

import open_clip_train.main as native
from open_clip_train.params import parse_args
from open_clip_train.distributed import is_using_distributed, world_info_from_env

from uncertainty_clip.dropout import configure_visual_dropout, configure_feature_dropout


def manifest_inputs(directory, manifest=None):
    """Resolve portable shard names; never execute arguments stored in a manifest."""
    root = directory.expanduser().resolve()
    if any(token in str(root) for token in ("{", "}", "::")):
        raise ValueError("Dataset path cannot contain braces or ::")
    if manifest is None:
        manifest = json.loads((root / "manifests/dataset.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Dataset manifest must be a JSON object")
    names, count = manifest.get("shards"), manifest.get("samples")
    if type(count) is not int or count <= 0:
        raise ValueError("Dataset manifest samples must be a positive integer")
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.tar", name)
                   for name in names) or len(set(names)) != len(names)):
        raise ValueError("Dataset manifest needs unique safe .tar basenames")
    for name in names:
        path = root / name
        if not path.is_file() or path.resolve().parent != root:
            raise ValueError(f"Missing shard or shard outside dataset directory: {path}")
    indices = [re.fullmatch(r"cc12m-train-(\d{4})\.tar", name) for name in names]
    numbers = [int(match[1]) for match in indices if match]
    if len(numbers) == len(names) and numbers == list(range(numbers[0], numbers[-1] + 1)):
        source = str(root / f"cc12m-train-{{{numbers[0]:04d}..{numbers[-1]:04d}}}.tar")
    else:
        source = "::".join(str(root / name) for name in names)
    return ["--train-data", source, "--train-num-samples", str(count)]


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--mc-dropout", type=float, default=0.0)
    parser.add_argument("--mc-dropout-placement", choices=("spatial", "feature"), default="spatial")
    parser.add_argument("--data-dir", type=Path, help="Use <directory>/manifests/dataset.json")
    parser.add_argument("--coco-val", type=Path, help="Use CC12M split.json and this Karpathy validation manifest")
    custom, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not 0 <= custom.mc_dropout < 1:
        raise ValueError("--mc-dropout must be in [0, 1).")
    arguments = [
        "--model", "RN50",
        "--logs", "runs",
        "--csv-separator", ",",
        "--csv-img-key", "filepath",
        "--csv-caption-key", "title",
    ] + remaining
    if "--help" in remaining or "-h" in remaining:
        print("Project options:\n  --data-dir PATH       Read PATH/manifests/dataset.json\n"
              "  --mc-dropout P        Train visual dropout; requires --name\n"
              "  --mc-dropout-placement spatial|feature (default: spatial)\n"
              "  --coco-val PATH       CC12M holdout + Karpathy validation manifest\n"
              "\nNative OpenCLIP options:")
    args = parse_args(arguments)
    split = None
    if custom.coco_val:
        from uncertainty_clip.splits import validate_split
        if custom.data_dir is None or not args.name or not args.logs or args.logs.lower() == "none":
            raise ValueError("CC12M/COCO evaluation requires --data-dir, --coco-val, --name and enabled --logs")
        if args.val_data or args.val_num_samples or custom.mc_dropout or args.accum_freq != 1:
            raise ValueError("CC12M/COCO evaluation owns the validation input and requires ordinary CLIP with accumulation 1")
        if args.horovod or is_using_distributed() or world_info_from_env()[2] != 1:
            raise ValueError("CC12M/COCO evaluation currently supports one GPU/process")
        split = validate_split(custom.data_dir)
    if custom.data_dir is not None:
        if args.train_data is not None or args.train_num_samples is not None:
            raise ValueError("--data-dir cannot be combined with --train-data or --train-num-samples")
        if args.dataset_type not in ("auto", "webdataset"):
            raise ValueError("--data-dir TAR manifests require --dataset-type auto or webdataset")
        arguments += manifest_inputs(custom.data_dir, split["train"] if split else None)
        if split:
            val_inputs = manifest_inputs(custom.data_dir, split["validation"])
            arguments += ["--val-data", val_inputs[1], "--val-num-samples", val_inputs[3]]
        args = parse_args(arguments)
    if args.dataset_type == "webdataset" and args.val_data and str(args.val_data).split("?", 1)[0].endswith(".csv"):
        raise ValueError("CSV validation with WebDataset training requires --dataset-type auto")
    if custom.mc_dropout and (not args.name or not args.logs or args.logs.lower() == "none"):
        raise ValueError("MC dropout requires explicit --name and enabled --logs to preserve its recipe.")
    recipe_path = Path(args.logs) / args.name / "dropout.json" if args.name and args.logs else None
    if recipe_path is not None and recipe_path.is_file():
        recipe = json.loads(recipe_path.read_text())
        if (recipe["model"], recipe["probability"], recipe["seed"]) != (
                args.model, custom.mc_dropout, args.seed) or recipe.get("placement", "spatial") != custom.mc_dropout_placement:
            raise ValueError("Run dropout recipe changed; use a new run name.")
    elif custom.mc_dropout and args.resume and args.resume != "latest":
        raise ValueError("Resume through the original run directory containing dropout.json.")
    if custom.mc_dropout == 0:
        if custom.coco_val:
            from uncertainty_clip.evaluate import training_evaluation
            with training_evaluation(native, custom.coco_val):
                return native.main(arguments)
        return native.main(arguments)
    local_feature_init = (custom.mc_dropout_placement == "feature" and args.pretrained
                          and Path(args.pretrained).is_file())
    if (args.pretrained and not local_feature_init) or args.pretrained_image or args.distill_model or args.trace or args.torchscript:
        raise ValueError("Spatial dropout requires training from scratch; feature dropout also permits a local initialization checkpoint.")
    if args.horovod or is_using_distributed() or world_info_from_env()[2] != 1:
        raise ValueError("The initial dropout pilot supports a single GPU/process.")
    if args.accum_freq > 1:
        logging.warning(
            "MC dropout with native feature-cache accumulation uses fresh dropout masks during replay "
            "and updates BatchNorm buffers in both forwards; it is not equivalent to a single physical "
            "large batch. Validate this training recipe before interpreting its uncertainty results.")
    factory = native.create_model_and_transforms

    def create(*positional, **kwargs):
        model, train_transform, val_transform = factory(*positional, **kwargs)
        configure = configure_feature_dropout if custom.mc_dropout_placement == "feature" else configure_visual_dropout
        sites = configure(model, custom.mc_dropout)
        recipe = {"model": args.model, "probability": custom.mc_dropout,
                  "seed": args.seed, "sites": sites}
        if custom.mc_dropout_placement != "spatial":
            recipe["placement"] = custom.mc_dropout_placement
        if recipe_path.exists():
            if json.loads(recipe_path.read_text()) != recipe:
                raise ValueError("Dropout module layout differs from the saved recipe.")
        else:
            if any(recipe_path.parent.glob("checkpoints/*.pt")):
                raise ValueError("Existing checkpoint has no dropout recipe; use a new run.")
            recipe_path.parent.mkdir(parents=True, exist_ok=True)
            recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
        return model, train_transform, val_transform

    # OpenCLIP 3.2.0 has no model-transform callback; scope the factory adapter.
    with patch.object(native, "create_model_and_transforms", create):
        return native.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
