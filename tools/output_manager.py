import json
import os
import platform
import shutil
from datetime import datetime
from pathlib import Path

import yaml


class ExperimentManager:
    def __init__(
        self,
        project_root,
        exp_name,
        outputs_dir,
        model_type,
        seed,
        run_dir="",
        skip_src_backup=False,
    ):
        self.project_root = Path(project_root).resolve()
        self.exp_name = exp_name
        self.model_type = model_type
        self.seed = int(seed)
        self.skip_src_backup = skip_src_backup
        self.created_at = datetime.now()
        self.outputs_root = self._resolve_path(outputs_dir)
        self.run_id = Path(run_dir).name if run_dir else f"{self.created_at:%Y%m%d-%H%M%S}_{self.seed}"
        self.run_dir = self._resolve_path(run_dir) if run_dir else self.outputs_root / self.exp_name / self.run_id
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.logs_dir = self.run_dir / "logs"
        self.visualizations_dir = self.run_dir / "visualizations"
        self.predictions_dir = self.run_dir / "predictions"
        self.metrics_dir = self.run_dir / "metrics"
        self.src_backup_dir = self.run_dir / "src_backup"
        self.metadata_dir = self.run_dir / "metadata"
        self.config_dump_path = self.run_dir / "config.yaml"
        self.legacy_result_dir = self.project_root / "result" / f"{self.model_type}_{self.run_id}"

    def _resolve_path(self, path_str):
        path = Path(path_str)
        return path.resolve() if path.is_absolute() else (self.project_root / path).resolve()

    def prepare(self, wrapper_args, passthrough_args):
        if not self.run_dir.exists():
            self.run_dir.mkdir(parents=True, exist_ok=False)
        for path in [
            self.checkpoints_dir,
            self.logs_dir,
            self.visualizations_dir,
            self.predictions_dir,
            self.metrics_dir,
            self.src_backup_dir,
            self.metadata_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

        self._write_config_snapshot(wrapper_args, passthrough_args)
        self._write_command_record(passthrough_args)
        self._write_environment_snapshot()
        if not self.skip_src_backup:
            self._backup_sources()
        self._prepare_legacy_result_dir()

    def _write_config_snapshot(self, wrapper_args, passthrough_args):
        source_config_path = self.project_root / "src" / "config.yaml"
        source_config = {}
        if source_config_path.exists():
            source_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8")) or {}

        payload = {
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "project_root": str(self.project_root),
            "exp_name": self.exp_name,
            "model_type": self.model_type,
            "seed": self.seed,
            "run_id": self.run_id,
            "paths": {
                "outputs_root": str(self.outputs_root),
                "run_dir": str(self.run_dir),
                "checkpoints_dir": str(self.checkpoints_dir),
                "logs_dir": str(self.logs_dir),
                "visualizations_dir": str(self.visualizations_dir),
                "predictions_dir": str(self.predictions_dir),
                "metrics_dir": str(self.metrics_dir),
                "src_backup_dir": str(self.src_backup_dir),
                "legacy_result_dir": str(self.legacy_result_dir),
            },
            "wrapper_args": wrapper_args,
            "main_passthrough_args": passthrough_args,
            "source_config": source_config,
        }
        self.config_dump_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _write_command_record(self, passthrough_args):
        command = ["python", "main.py", *passthrough_args]
        (self.metadata_dir / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")

    def _write_environment_snapshot(self):
        env_info = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
            "mamba_default_env": os.environ.get("MAMBA_DEFAULT_ENV", ""),
            "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
        }
        try:
            import torch

            env_info["torch"] = torch.__version__
            env_info["cuda_available"] = bool(torch.cuda.is_available())
            env_info["torch_cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                env_info["device_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            env_info["torch_error"] = repr(exc)

        (self.metadata_dir / "environment.json").write_text(
            json.dumps(env_info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _backup_sources(self):
        copy_targets = [
            ("src", self.src_backup_dir / "src", True),
            ("tools", self.src_backup_dir / "tools", True),
            ("main.py", self.src_backup_dir / "main.py", False),
            ("requirements.txt", self.src_backup_dir / "requirements.txt", False),
            ("README.md", self.src_backup_dir / "README.md", False),
            ("OUTPUTS_USAGE.md", self.src_backup_dir / "OUTPUTS_USAGE.md", False),
            ("LICENSE", self.src_backup_dir / "LICENSE", False),
            (".gitignore", self.src_backup_dir / ".gitignore", False),
        ]
        for relative, destination, is_dir in copy_targets:
            source = self.project_root / relative
            if not source.exists():
                continue
            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            if is_dir:
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        source_config = self.project_root / "src" / "config.yaml"
        if source_config.exists():
            shutil.copy2(source_config, self.src_backup_dir / "config_source.yaml")

    def _prepare_legacy_result_dir(self):
        self.legacy_result_dir.mkdir(parents=True, exist_ok=True)
        mappings = {
            "log": self.logs_dir,
            "pred": self.predictions_dir,
            "save": self.checkpoints_dir,
        }
        for legacy_name, target in mappings.items():
            link_path = self.legacy_result_dir / legacy_name
            if link_path.exists() or link_path.is_symlink():
                if link_path.is_symlink() and link_path.resolve() == target.resolve():
                    continue
                raise FileExistsError(
                    f"Legacy path already exists and cannot be reused safely: {link_path}"
                )
            link_path.symlink_to(target, target_is_directory=True)

    def write_status(self, status_payload):
        payload = {"updated_at": datetime.now().isoformat(timespec="seconds"), **status_payload}
        (self.metadata_dir / "status.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def cleanup_legacy_result_dir(self):
        if not self.legacy_result_dir.exists():
            return
        for child in self.legacy_result_dir.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
        self.legacy_result_dir.rmdir()

        result_root = self.project_root / "result"
        if result_root.exists() and not any(result_root.iterdir()):
            result_root.rmdir()
