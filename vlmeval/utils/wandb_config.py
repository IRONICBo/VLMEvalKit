"""
WandB configuration module for VLMEvalKit
"""
import dataclasses
from typing import Optional, Dict, Any


@dataclasses.dataclass
class WandbConfig:
    """Configuration for Weights & Biases logging"""

    # Basic WandB settings
    project: str = "vlmeval"
    entity: Optional[str] = None
    name: Optional[str] = None
    tags: Optional[list] = None
    notes: Optional[str] = None

    # Run configuration
    save_code: bool = True
    resume: Optional[str] = None
    id: Optional[str] = None

    # Advanced settings
    mode: str = "online"  # "online", "offline", "disabled"
    dir: Optional[str] = None
    config: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for wandb.init()"""
        config_dict = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is not None:
                config_dict[field.name] = value
        return config_dict


def setup_wandb(
    model_name: str,
    dataset_names: list,
    work_dir: str,
    eval_id: str,
    wandb_config: Optional[WandbConfig] = None,
    **kwargs
):
    """
    Setup WandB logging for VLMEvalKit evaluation

    Args:
        model_name: Name of the model being evaluated
        dataset_names: List of dataset names
        work_dir: Working directory for outputs
        eval_id: Evaluation ID
        wandb_config: WandB configuration object
        **kwargs: Additional arguments to override config

    Returns:
        wandb.Run object or None if wandb is disabled
    """
    try:
        import wandb
    except ImportError:
        raise ImportError(
            "You are trying to use wandb which is not currently installed. "
            "Please install it using pip install wandb"
        )

    if wandb_config is None:
        wandb_config = WandbConfig()

    # Update config with kwargs
    for key, value in kwargs.items():
        if hasattr(wandb_config, key):
            setattr(wandb_config, key, value)

    # Set default run name if not provided
    if wandb_config.name is None:
        wandb_config.name = f"{model_name}_{eval_id}"

    # Set default tags if not provided
    if wandb_config.tags is None:
        wandb_config.tags = ["vlmeval", model_name] + dataset_names

    # Initialize wandb
    init_dict = wandb_config.to_dict()
    run = wandb.init(**init_dict)

    # Log basic configuration
    if run is not None:
        run.config.update({
            "model_name": model_name,
            "datasets": dataset_names,
            "work_dir": work_dir,
            "eval_id": eval_id,
        })

    return run


def log_evaluation_results(run, model_name: str, dataset_name: str, eval_results: dict):
    """
    Log evaluation results to WandB

    Args:
        run: WandB run object
        model_name: Name of the model
        dataset_name: Name of the dataset
        eval_results: Dictionary containing evaluation results
    """
    if run is None:
        return

    try:
        import wandb

        # Create metrics with proper prefixes
        metrics = {}

        if isinstance(eval_results, dict):
            for key, value in eval_results.items():
                if isinstance(value, (int, float)):
                    metrics[f"{dataset_name}/{key}"] = value
                elif isinstance(value, dict):
                    # Handle nested dictionaries
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, (int, float)):
                            metrics[f"{dataset_name}/{key}/{sub_key}"] = sub_value

        # Log metrics
        if metrics:
            run.log(metrics)

        # Log summary metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                run.summary[key] = value

    except Exception as e:
        print(f"Warning: Failed to log evaluation results to wandb: {e}")


def log_output_files(run, model_name: str, dataset_name: str, output_files: list):
    """
    Log output files to WandB as artifacts

    Args:
        run: WandB run object
        model_name: Name of the model
        dataset_name: Name of the dataset
        output_files: List of file paths to upload
    """
    if run is None:
        return

    try:
        import wandb
        import os

        # Create artifact for this evaluation
        artifact_name = f"{model_name}_{dataset_name}_outputs"
        artifact = wandb.Artifact(
            name=artifact_name,
            type="evaluation_outputs",
            description=f"Output files from {model_name} evaluation on {dataset_name}"
        )

        # Add files to artifact
        files_added = 0
        for file_path in output_files:
            if os.path.exists(file_path):
                try:
                    # Get relative path for better organization
                    rel_path = os.path.relpath(file_path)
                    artifact.add_file(file_path, name=rel_path)
                    files_added += 1
                    print(f"Added file to WandB artifact: {rel_path}")
                except Exception as e:
                    print(f"Warning: Failed to add file {file_path} to artifact: {e}")

        # Log artifact if any files were added
        if files_added > 0:
            run.log_artifact(artifact)
            print(f"Logged {files_added} output files to WandB artifact: {artifact_name}")

    except Exception as e:
        print(f"Warning: Failed to log output files to wandb: {e}")


def find_output_files(work_dir: str, model_name: str, dataset_name: str, eval_id: str):
    """
    Find output files for a specific model and dataset evaluation

    Args:
        work_dir: Working directory
        model_name: Name of the model
        dataset_name: Name of the dataset
        eval_id: Evaluation ID

    Returns:
        List of output file paths
    """
    import os
    import glob

    output_files = []

    # Common output directory pattern
    output_dir = os.path.join(work_dir, model_name, eval_id)

    if os.path.exists(output_dir):
        # Look for various output file types
        patterns = [
            f"{model_name}_{dataset_name}.xlsx",
            f"{model_name}_{dataset_name}_*.xlsx",
            f"{model_name}_{dataset_name}_*.csv",
            f"{model_name}_{dataset_name}_*.pkl",
            f"{model_name}_{dataset_name}_*.json",
            f"{model_name}_{dataset_name}_result.pkl",
            f"{model_name}_{dataset_name}_openai_result.pkl",
            f"{model_name}_{dataset_name}_openai_result.xlsx",
            f"{model_name}_{dataset_name}_acc.csv"
        ]

        for pattern in patterns:
            file_pattern = os.path.join(output_dir, pattern)
            matching_files = glob.glob(file_pattern)
            output_files.extend(matching_files)

    # Remove duplicates and return
    return list(set(output_files))


def log_model_config(run, model_config: dict):
    """
    Log model configuration to WandB

    Args:
        run: WandB run object
        model_config: Dictionary containing model configuration
    """
    if run is None:
        return

    try:
        run.config.update({"model_config": model_config})
    except Exception as e:
        print(f"Warning: Failed to log model config to wandb: {e}")


def log_dataset_info(run, dataset_name: str, dataset_info: dict):
    """
    Log dataset information to WandB

    Args:
        run: WandB run object
        dataset_name: Name of the dataset
        dataset_info: Dictionary containing dataset information
    """
    if run is None:
        return

    try:
        run.config.update({f"dataset_{dataset_name}": dataset_info})
    except Exception as e:
        print(f"Warning: Failed to log dataset info to wandb: {e}")


def finish_wandb_run(run):
    """
    Finish WandB run

    Args:
        run: WandB run object
    """
    if run is None:
        return

    try:
        run.finish()
    except Exception as e:
        print(f"Warning: Failed to finish wandb run: {e}")