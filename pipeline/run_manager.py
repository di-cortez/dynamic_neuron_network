import datetime
import json
import shutil
import time
from pathlib import Path
from typing import Any, List, Tuple

from pipeline.architecture_sampler import generate_random_architecture_spec
from pipeline.generate_dataset import generate_data
from pipeline.train_model import train_model_dynamic

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PARAMS_FILE = BASE_DIR / "default_run_params.txt"
PRESENT_PARAMS_FILE = BASE_DIR / "present_run_params.txt"


def _now_iso() -> str:
    return datetime.datetime.now().isoformat()


def _load_json(path: Path, fallback: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"Warning: Could not read {path}: {exc}")
        return fallback


def ensure_default_params_file() -> dict:
    """Create a default params file if missing and return its content."""
    default_payload = {
        "dataset": {"num_images": 20000, "image_size": 30, "num_classes": 6, "color_mode": "random"},
        "train_params": {"num_epochs": 10, "batch_size": 64, "learning_rate": 0.001},
        "checkpoint_interval": 5,
        "name": "default_run",
    }
    if not DEFAULT_PARAMS_FILE.exists():
        DEFAULT_PARAMS_FILE.write_text(json.dumps(default_payload, indent=2), encoding="utf-8")
    return _load_json(DEFAULT_PARAMS_FILE, default_payload)


def ensure_present_state() -> dict:
    base_state = {
        "status": "idle",
        "mode": "",
        "current_run_index": 0,
        "runs": [],
        "updated_at": _now_iso(),
    }
    if not PRESENT_PARAMS_FILE.exists():
        PRESENT_PARAMS_FILE.write_text(json.dumps(base_state, indent=2), encoding="utf-8")
        return base_state
    return _load_json(PRESENT_PARAMS_FILE, base_state)


def persist_state(state: dict) -> None:
    state["updated_at"] = _now_iso()
    PRESENT_PARAMS_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def ensure_defaults(dataset_cfg: dict, train_params: dict) -> tuple[dict, dict]:
    dataset_cfg.setdefault("num_images", 20000)
    dataset_cfg.setdefault("image_size", 30)
    dataset_cfg.setdefault("num_classes", 6)

    train_params.setdefault("num_epochs", 10)
    train_params.setdefault("batch_size", 64)
    train_params.setdefault("learning_rate", 0.001)
    return dataset_cfg, train_params


def load_existing_summary(summary_path: Path) -> list:
    if not summary_path.exists():
        return []
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return [data]
    except Exception as exc:
        print(f"Warning: Could not parse existing summary at {summary_path}: {exc}")
    return []


def build_summary_entry(
    arch_spec: dict,
    final_accuracy: float,
    duration_seconds: float,
    duration_str: str,
    start_iso: str,
    end_iso: str,
    data_source_path: Path,
    model_save_path: Path,
    run_type: str,
    checkpoint_path: str | None,
) -> dict:
    return {
        "dataset": arch_spec.get("dataset", {}),
        "train_params": arch_spec.get("train_params", {}),
        "cnn_arch": arch_spec.get("cnn_arch", {}),
        "fcnn_arch": arch_spec.get("fcnn_arch", {}),
        "training": {
            "run_type": run_type,
            "final_accuracy": final_accuracy,
            "runtime_seconds": int(duration_seconds),
            "runtime_human": duration_str,
            "started_at": start_iso,
            "finished_at": end_iso,
            "data_source_path": str(data_source_path),
            "model_save_path": str(model_save_path),
            "checkpoint_used": bool(checkpoint_path),
            "checkpoint_path": checkpoint_path or "",
        },
    }


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base or {})
    merged.update(override or {})
    return merged


def _prepare_runs_from_payload(base_defaults: dict, payload: Any, mode: str) -> List[dict]:
    if isinstance(payload, dict) and "runs" in payload:
        run_list = payload["runs"]
    elif isinstance(payload, list):
        run_list = payload
    else:
        run_list = [payload]

    runs: List[dict] = []
    for idx, raw_run in enumerate(run_list):
        raw_run = raw_run or {}
        rand_arch = generate_random_architecture_spec()
        dataset_cfg = _merge(base_defaults.get("dataset", {}), raw_run.get("dataset", {}))
        train_params = _merge(base_defaults.get("train_params", {}), raw_run.get("train_params", {}))
        dataset_cfg, train_params = ensure_defaults(dataset_cfg, train_params)

        run_spec = {
            "name": raw_run.get("name") or raw_run.get("id") or f"run_{idx + 1}",
            "dataset": dataset_cfg,
            "train_params": train_params,
            "cnn_arch": _merge(rand_arch.get("cnn_arch", {}), raw_run.get("cnn_arch", {})),
            "fcnn_arch": _merge(rand_arch.get("fcnn_arch", {}), raw_run.get("fcnn_arch", {})),
            "color_mode": dataset_cfg.get("color_mode", base_defaults.get("color_mode", "random")),
            "dataset_path": raw_run.get("dataset_path"),
            "model_save_path": raw_run.get("model_save_path"),
            "checkpoint_interval": raw_run.get(
                "checkpoint_interval",
                base_defaults.get("checkpoint_interval", 5),
            ),
            "status": "pending",
            "epochs_completed": int(raw_run.get("epochs_completed", 0)),
            "total_epochs": train_params.get("num_epochs", base_defaults.get("train_params", {}).get("num_epochs", 0)),
            "last_checkpoint": raw_run.get("last_checkpoint", ""),
            "best_val_acc": raw_run.get("best_val_acc", 0.0),
            "mode": mode,
        }
        runs.append(run_spec)
    return runs


def bootstrap_runs(mode: str, params_path: Path, base_defaults: dict) -> List[dict]:
    payload = _load_json(params_path, base_defaults)
    return _prepare_runs_from_payload(base_defaults, payload, mode)


def _copy_class_map(source_dir: Path, target_dir: Path) -> None:
    try:
        shutil.copy(source_dir / "class_map.json", target_dir)
        print("Copied class_map.json.")
    except FileNotFoundError:
        print("Warning: 'class_map.json' not found. Creating new one.")
        class_map = {
            0: "ellipse",
            1: "rectangle",
            2: "rhombus",
            3: "star",
            4: "triangle",
            5: "crescent",
        }
        with open(target_dir / "class_map.json", "w", encoding="utf-8") as f:
            json.dump(class_map, f, indent=2)


def prepare_paths_for_run(run_spec: dict) -> Tuple[Path, Path, str]:
    dataset_path = run_spec.get("dataset_path")
    color_mode = run_spec.get("color_mode", "random")

    if dataset_path:
        data_source_path = Path(dataset_path)
        if not data_source_path.exists() or not (data_source_path / "images.zip").exists():
            raise FileNotFoundError(f"Dataset folder not found or images.zip missing at {data_source_path}")
        if run_spec.get("model_save_path"):
            model_save_path = Path(run_spec["model_save_path"])
            model_save_path.mkdir(parents=True, exist_ok=True)
            run_type = "resume" if run_spec.get("last_checkpoint") else "existing_dataset"
        else:
            # Use yymmdd to keep run folders sorted chronologically.
            timestamp = datetime.datetime.now().strftime("%y%m%d_%H%M")
            model_folder_name = f"{run_spec.get('name', 'model')}_{timestamp}"
            model_save_path = data_source_path / model_folder_name
            model_save_path.mkdir(parents=True, exist_ok=True)
            run_type = "existing_dataset"
        _copy_class_map(data_source_path, model_save_path)
    else:
        print("GENERATING NEW DATASET for new model training")
        data_source_path = Path(
            generate_data(
                num_images=run_spec["dataset"].get("num_images", 20000),
                img_size=run_spec["dataset"].get("image_size", 30),
                color_mode=color_mode,
            )
        )
        model_save_path = data_source_path
        run_spec["dataset_path"] = str(data_source_path)
        run_type = "fresh"

    return data_source_path, model_save_path, run_type


def build_arch_spec(run_spec: dict) -> dict:
    dataset_cfg, train_params = ensure_defaults(
        dict(run_spec.get("dataset", {})), dict(run_spec.get("train_params", {}))
    )
    return {
        "dataset": dataset_cfg,
        "train_params": train_params,
        "cnn_arch": dict(run_spec.get("cnn_arch", {})),
        "fcnn_arch": dict(run_spec.get("fcnn_arch", {})),
    }


def epoch_state_updater(state: dict, run_index: int):
    def _update(payload: dict):
        runs = state.get("runs", [])
        if run_index >= len(runs):
            return
        runs[run_index]["epochs_completed"] = payload.get("epoch", 0) + 1
        runs[run_index]["last_checkpoint"] = payload.get("last_checkpoint", "")
        runs[run_index]["best_val_acc"] = payload.get("best_val_acc", runs[run_index].get("best_val_acc", 0.0))
        persist_state(state)

    return _update


def run_single_training(run_spec: dict, resume_checkpoint: str | None, state: dict, run_index: int) -> float:
    data_source_path, model_save_path, run_type = prepare_paths_for_run(run_spec)
    architecture_spec = build_arch_spec(run_spec)
    checkpoint_to_use = resume_checkpoint or run_spec.get("last_checkpoint")
    if checkpoint_to_use and not Path(checkpoint_to_use).exists():
        print(f"Warning: checkpoint {checkpoint_to_use} not found. Starting from scratch.")
        checkpoint_to_use = None
    checkpoint_interval = run_spec.get("checkpoint_interval", 5)

    experiment_start_time = time.time()
    experiment_start_iso = _now_iso()

    state["current_run_index"] = run_index
    state["runs"][run_index]["status"] = "running"
    state["runs"][run_index]["dataset_path"] = str(data_source_path)
    state["runs"][run_index]["model_save_path"] = str(model_save_path)
    persist_state(state)

    final_val_accuracy = train_model_dynamic(
        data_source_path=str(data_source_path),
        model_save_path=str(model_save_path),
        arch_spec=architecture_spec,
        run_name=run_spec.get("name"),
        checkpoint_path=checkpoint_to_use,
        checkpoint_interval=checkpoint_interval,
        epoch_callback=epoch_state_updater(state, run_index),
    )

    experiment_end_time = time.time()
    experiment_end_iso = _now_iso()
    total_duration_seconds = experiment_end_time - experiment_start_time
    minutes = total_duration_seconds // 60
    seconds = total_duration_seconds % 60
    duration_str = f"{int(minutes)} minute(s) and {seconds:.0f} second(s)"

    summary_file_path = Path(model_save_path) / "summary.txt"
    summary_entry = build_summary_entry(
        arch_spec=architecture_spec,
        final_accuracy=final_val_accuracy,
        duration_seconds=total_duration_seconds,
        duration_str=duration_str,
        start_iso=experiment_start_iso,
        end_iso=experiment_end_iso,
        data_source_path=data_source_path,
        model_save_path=model_save_path,
        run_type=run_type if not resume_checkpoint else "resume",
        checkpoint_path=checkpoint_to_use,
    )

    existing_runs = load_existing_summary(summary_file_path)
    existing_runs.append(summary_entry)
    print(f"Writing JSON summary to {summary_file_path}")
    with open(summary_file_path, "w", encoding="utf-8") as f:
        json.dump(existing_runs, f, indent=2)

    state["runs"][run_index]["status"] = "done"
    state["runs"][run_index]["epochs_completed"] = architecture_spec["train_params"].get("num_epochs", 0)
    state["runs"][run_index]["best_val_acc"] = final_val_accuracy
    state["current_run_index"] = min(run_index + 1, len(state.get("runs", [])) - 1)
    persist_state(state)

    print("\n" + "=" * 50)
    print("Finished")
    print(f"New model and summary saved in: {model_save_path}")
    print(f"Runtime: {duration_str}")
    print("=" * 50)
    return final_val_accuracy


def find_resume_index(state: dict) -> int:
    for idx, run in enumerate(state.get("runs", [])):
        if run.get("status") != "done":
            return idx
    return len(state.get("runs", []))


def orchestrate_runs(mode: str, params_file: str, resume_sequence: bool, checkpoint_path: str | None) -> None:
    base_defaults = ensure_default_params_file()
    params_path = Path(params_file) if params_file else DEFAULT_PARAMS_FILE
    if not params_path.exists():
        raise FileNotFoundError(f"Parameter file not found: {params_path}")

    state = ensure_present_state()

    if resume_sequence and state.get("runs"):
        print(f"Resuming sequence from {PRESENT_PARAMS_FILE}")
        runs = state.get("runs", [])
        start_index = find_resume_index(state)
        state["status"] = "running"
    else:
        runs = bootstrap_runs(mode, params_path, base_defaults)
        state = {
            "status": "running",
            "mode": mode,
            "current_run_index": 0,
            "runs": runs,
            "updated_at": _now_iso(),
        }
        persist_state(state)
        start_index = 0

    for idx in range(start_index, len(runs)):
        run_spec = runs[idx]
        if run_spec.get("status") == "done":
            continue
        ckpt = checkpoint_path if checkpoint_path else run_spec.get("last_checkpoint")
        run_spec.setdefault("name", f"run_{idx + 1}")
        run_single_training(run_spec, ckpt, state, idx)

    state["status"] = "completed"
    persist_state(state)
    print("All requested runs completed.")
