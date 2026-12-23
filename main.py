"""Run a policy search experiment, e.g. ``python main.py configs/swimmer.yaml``."""

import argparse
from pathlib import Path

import yaml
from dotenv import load_dotenv

from bmps.training import run

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "default.yaml"


def parse_config(arguments=None):
    """Merge the defaults, the experiment config and the command-line overrides."""
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="experiment config")
    for key, value in config.items():
        parser.add_argument(
            f"--{key.replace('_', '-')}",
            type=yaml.safe_load,
            default=argparse.SUPPRESS,
            help=f"default: {value}",
        )
    overrides = vars(parser.parse_args(arguments))

    path = overrides.pop("config")
    experiment = yaml.safe_load(path.read_text(encoding="utf-8"))
    unknown = set(experiment) - set(config)
    if unknown:
        parser.error(f"unknown keys in {path}: {sorted(unknown)}")
    config.update(experiment)
    config.update(overrides)
    config["run_name"] = config["run_name"] or path.stem
    return config


if __name__ == "__main__":
    load_dotenv()
    run(parse_config())
