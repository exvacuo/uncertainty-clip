"""Native OpenCLIP training with project CSV conventions and optional MC dropout."""

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import open_clip_train.main as native
from open_clip_train.params import parse_args

from uncertainty_clip.dropout import configure_visual_dropout


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--mc-dropout", type=float, default=0.0)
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
    args = parse_args(arguments)
    if custom.mc_dropout and (not args.name or not args.logs or args.logs.lower() == "none"):
        raise ValueError("MC dropout requires explicit --name and enabled --logs to preserve its recipe.")
    recipe_path = Path(args.logs) / args.name / "dropout.json" if args.name and args.logs else None
    if recipe_path is not None and recipe_path.is_file():
        recipe = json.loads(recipe_path.read_text())
        if (recipe["model"], recipe["probability"], recipe["seed"]) != (
                args.model, custom.mc_dropout, args.seed):
            raise ValueError("Run dropout recipe changed; use a new run name.")
    elif custom.mc_dropout and args.resume and args.resume != "latest":
        raise ValueError("Resume through the original run directory containing dropout.json.")
    if custom.mc_dropout == 0:
        return native.main(arguments)
    if args.pretrained or args.pretrained_image or args.distill_model or args.trace or args.torchscript:
        raise ValueError("The dropout pilot requires ordinary CLIP trained from scratch.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The initial dropout pilot supports a single GPU/process.")
    factory = native.create_model_and_transforms

    def create(*positional, **kwargs):
        model, train_transform, val_transform = factory(*positional, **kwargs)
        sites = configure_visual_dropout(model, custom.mc_dropout)
        recipe = {"model": args.model, "probability": custom.mc_dropout,
                  "seed": args.seed, "sites": sites}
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
    main()
