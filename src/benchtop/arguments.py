"""Argument parser for the benchtop CLI."""

import argparse
import os

ASCII_HEADER = r"""
        .   °                .......                                     °   
       | .° |                :.   .:                                   (  .° )
       | °  |                .'   '.                                    |°  |
       |° . |                |     |                                   /°  ° \
      (______)               `_____'                                  (_______) 
▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌▌
  ▄▄▄▄▄▄▄▄▄   ▄▄▄▄▄▄▄▄▄▄  ▄▄        ▄  ▄▄▄▄▄▄▄▄▄▄  ▄        ▄  ▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄ 
 ▐░░░░░░░░░▌ ▐░░░░░░░░░░▌▐░░▌      ▐░▌▐░░░░░░░░░░▌▐░▌      ▐░▌▐░░░░░░░░░░▌▐░░░░░░░░░░▌▐░░░░░░░░░░▌
 ▐░█▀▀▀▀▀▀█░▌▐░█▀▀▀▀▀▀▀▀ ▐░▌░▌     ▐░▌▐░█▀▀▀▀▀▀▀▀ ▐░▌      ▐░▌ ▀▀▀▀█░█▀▀▀ ▐░█▀▀▀▀▀▀█░▌▐░█▀▀▀▀▀▀█░▌
 ▐░█▄▄▄▄▄▄█░▌▐░█▄▄▄▄▄▄▄▄ ▐░▌ ▐░▌   ▐░▌▐░▌         ▐░█▄▄▄▄▄▄█░▌     ▐░▌    ▐░▌      ▐░▌▐░█▄▄▄▄▄▄█░▌
 ▐░░░░░░░░░▌ ▐░░░░░░░░░░▌▐░▌  ▐░▌  ▐░▌▐░▌         ▐░░░░░░░░░░▌     ▐░▌    ▐░▌      ▐░▌▐░░░░░░░░░░▌
 ▐░█▀▀▀▀▀▀█░▌▐░█▀▀▀▀▀▀▀▀ ▐░▌   ▐░▌ ▐░▌▐░▌         ▐░█▀▀▀▀▀▀█░▌     ▐░▌    ▐░▌      ▐░▌▐░█▀▀▀▀▀▀▀▀ 
 ▐░█▄▄▄▄▄▄█░▌▐░█▄▄▄▄▄▄▄▄ ▐░▌     ▐░▐░▌▐░█▄▄▄▄▄▄▄▄ ▐░▌      ▐░▌     ▐░▌    ▐░█▄▄▄▄▄▄█░▌▐░▌          
 ▐░░░░░░░░░▌ ▐░░░░░░░░░░▌▐░▌      ▐░░▌▐░░░░░░░░░░▌▐░▌      ▐░▌     ▐░▌    ▐░░░░░░░░░░▌▐░▌          
  ▀▀▀▀▀▀▀▀▀   ▀▀▀▀▀▀▀▀▀▀  ▀        ▀▀  ▀▀▀▀▀▀▀▀▀▀  ▀        ▀       ▀      ▀▀▀▀▀▀▀▀▀▀  ▀           
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description=ASCII_HEADER,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    shared_parser = argparse.ArgumentParser(add_help=False)
    global_group = shared_parser.add_argument_group("Global Options")
    global_group.add_argument(
        "-v", "--verbose",
        action="store_true",
        dest="verbose",
        help="Enable verbose logging.",
    )
    global_group.add_argument("-p", "--path", help="Path to benchmark YAML.")
    global_group.add_argument("-n", "--name", help="Descriptive name for this run.")
    global_group.add_argument(
        "-o", "--output",
        default=".",
        help="Output directory (default: current directory).",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    experiment_parser = subparsers.add_parser(
        "experiment",
        parents=[shared_parser],
        help="Run PEtab-style simulation experiments",
    )
    subparsers.add_parser(
        "design",
        parents=[shared_parser],
        help="Print an ASCII preview of the experiment design (does not simulate)",
    )
    exp_group = experiment_parser.add_argument_group("Experiment Options")

    exp_group.add_argument(
        "--simulator", "-s",
        type=str,
        default=None,
        help=(
            "Simulation backend for all problems (tellurium, amici, bngsim, rover). "
            "Overrides per-problem YAML simulator; default uses YAML or tellurium."
        ),
    )
    exp_group.add_argument(
        "--cores", "-c",
        type=int,
        default=os.cpu_count(),
        help=f"Parallel processes (default: {os.cpu_count()}).",
    )
    exp_group.add_argument(
        "--cache_dir",
        type=str,
        default="./.cache",
        help="Cache directory for simulation trajectories.",
    )
    exp_group.add_argument(
        "--load_index",
        action="store_true",
        default=False,
        help="Resume from an existing cache index.",
    )
    exp_group.add_argument(
        "--No_Observables",
        action="store_true",
        help="Skip observable calculation after simulation.",
    )
    exp_group.add_argument(
        "--catchall",
        metavar="KEY=VALUE",
        nargs="*",
        help="Additional experiment arguments as key=value pairs.",
    )
    exp_group.add_argument(
        "--run_all",
        default=None,
        help="Run all benchmarks in the given directory.",
    )
    exp_group.add_argument(
        "--no_confirm",
        action="store_true",
        help="Overwrite an existing cache directory without erroring. Unused when --load_index is set.",
    )
    exp_group.add_argument(
        "--leave_cache",
        action="store_true", 
        help="Skips removal of the cache directory following observable calculations",
    )

    return parser.parse_args()
