import argparse
import json
import subprocess
import sys
from pathlib import Path

from output_manager import ExperimentManager


def pop_arg(args, flag):
    cleaned = []
    idx = 0
    while idx < len(args):
        item = args[idx]
        if item == flag:
            idx += 2
            continue
        if item.startswith(flag + "="):
            idx += 1
            continue
        cleaned.append(item)
        idx += 1
    return cleaned


def get_arg_value(args, flag, default=None):
    for idx, item in enumerate(args):
        if item == flag and idx + 1 < len(args):
            return args[idx + 1]
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return default


def is_truthy(value):
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def main():
    parser = argparse.ArgumentParser(
        description="Run TASR-PCL with structured output directories."
    )
    parser.add_argument("--exp_name", default="TASR-PCL")
    parser.add_argument("--outputs_dir", default="../outputs")
    parser.add_argument("--run_dir", default="")
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip_src_backup", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--allow_partial_eval", action="store_true")
    parser.add_argument("--keep_legacy_result", action="store_true")
    args, passthrough = parser.parse_known_args()

    project_root = Path(args.project_root).resolve()
    seed = args.seed if args.seed is not None else int(get_arg_value(passthrough, "--seed", 1234))
    model_type = get_arg_value(passthrough, "--model_type", "TASR-PCL")
    debug_mode = is_truthy(get_arg_value(passthrough, "--debug", None))

    passthrough = pop_arg(passthrough, "--time")
    passthrough = pop_arg(passthrough, "--seed")
    passthrough.extend(["--seed", str(seed)])

    manager = ExperimentManager(
        project_root=project_root,
        exp_name=args.exp_name,
        outputs_dir=args.outputs_dir,
        model_type=model_type,
        seed=seed,
        run_dir=args.run_dir,
        skip_src_backup=args.skip_src_backup,
    )
    passthrough.extend(["--time", manager.run_id])

    wrapper_args = {
        "exp_name": args.exp_name,
        "outputs_dir": args.outputs_dir,
        "run_dir": args.run_dir,
        "project_root": str(project_root),
        "seed": seed,
        "skip_src_backup": args.skip_src_backup,
        "skip_eval": args.skip_eval,
        "allow_partial_eval": args.allow_partial_eval,
        "keep_legacy_result": args.keep_legacy_result,
    }
    manager.prepare(wrapper_args=wrapper_args, passthrough_args=passthrough)

    main_command = [sys.executable, "main.py", *passthrough]
    result = subprocess.run(main_command, cwd=project_root, check=False)

    status_payload = {
        "main_return_code": result.returncode,
        "main_command": main_command,
    }

    prediction_path = manager.predictions_dir / f"{seed}.csv"
    metrics_path = manager.metrics_dir / f"{seed}.metrics.json"
    if not args.skip_eval and prediction_path.exists():
        eval_command = [
            sys.executable,
            "tools/evaluate_predictions.py",
            "--pred_csv",
            str(prediction_path),
            "--data_json",
            "../Dataset/zs-csd/test_data.json",
            "--output_json",
            str(metrics_path),
        ]
        if args.allow_partial_eval or debug_mode:
            eval_command.append("--allow_partial")
        eval_result = subprocess.run(eval_command, cwd=project_root, check=False)
        status_payload["eval_return_code"] = eval_result.returncode
        status_payload["metrics_path"] = str(metrics_path) if metrics_path.exists() else ""
        if metrics_path.exists():
            status_payload["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))

    manager.write_status(status_payload)
    if not args.keep_legacy_result:
        manager.cleanup_legacy_result_dir()
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
