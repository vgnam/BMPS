"""Experiment setup and the main optimization loop."""

import csv
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from bmps.envs import Task
from bmps.models import ChatModel
from bmps.optimizers import BMPS, ProPS, ProPSPlus
from bmps.policies import LinearPolicy, MLPPolicy, RandomSubspace, TabularPolicy

MAX_ITERATION_ATTEMPTS = 5


def build_optimizer(config):
    """Create the task, the policy, the models and the optimizer of a run."""
    method = config["method"]
    if method not in ("props", "props_plus", "bmps"):
        raise ValueError(f"Unknown method '{method}'")
    if config["policy"] == "mlp" and method != "bmps":
        raise ValueError("MLP policies are only supported by BMPS")

    rng = np.random.default_rng(config["seed"])
    task = Task(
        config["env_id"],
        config["horizon"],
        config["env_kwargs"],
        render=method == "bmps" and config["use_vlm"],
        seed=config["seed"],
    )
    policy = build_policy(config, task, rng)
    llm = ChatModel(
        config["llm_model"],
        config["llm_temperature"],
        max_attempts=5,
        retry_delay=10,
        api_key=config["llm_api_key"],
        api_base=config["llm_api_base"],
    )
    if method == "props":
        return ProPS(task, policy, llm, config, rng)
    if method == "props_plus":
        return ProPSPlus(task, policy, llm, config, rng)

    vlm = None
    if config["use_vlm"]:
        vlm = ChatModel(
            config["vlm_model"],
            config["vlm_temperature"],
            max_attempts=3,
            retry_delay=5,
            api_key=config["vlm_api_key"],
            api_base=config["vlm_api_base"],
        )
    subspace = None
    if config["latent_dim"] is not None:
        subspace = RandomSubspace(
            policy.num_parameters,
            config["latent_dim"],
            seed=config["latent_seed"],
            scale=config["latent_scale"],
        )
    return BMPS(task, policy, llm, config, rng, vlm, subspace)


def build_policy(config, task, rng):
    kind = config["policy"]
    if (kind == "tabular") != task.discrete_states:
        raise ValueError(f"Policy '{kind}' does not fit the states of {task.env_id}")
    if kind == "tabular":
        return TabularPolicy(task.state_dim, task.action_dim, rng)
    arguments = (task.state_dim, task.action_dim, task.discrete_actions, rng)
    if kind == "linear":
        return LinearPolicy(*arguments)
    if kind == "mlp":
        return MLPPolicy(*arguments, hidden_sizes=config["hidden_sizes"])
    raise ValueError(f"Unknown policy '{kind}'")


def run(config):
    """Run one experiment and return the directory with its results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{config['run_name']}_{config['method']}_{timestamp}"
    log_dir = Path(config["log_dir"], name)
    log_dir.mkdir(parents=True)
    logged_config = {k: v for k, v in config.items() if not k.endswith("_api_key")}
    (log_dir / "config.yaml").write_text(
        yaml.safe_dump(logged_config, sort_keys=False), encoding="utf-8"
    )
    print(f"Logging to {log_dir}")

    optimizer = build_optimizer(config)
    start = time.time()
    try:
        optimizer.warm_up()
        print(f"Warm-up done, best return {optimizer.best.mean_return:.2f}")
        save_history(optimizer, log_dir)

        for iteration in range(config["num_iterations"]):
            iteration_dir = log_dir / f"iteration_{iteration:03d}"
            iteration_dir.mkdir()
            mean_return = run_iteration(optimizer, iteration_dir)

            save_history(optimizer, log_dir)
            row = progress_row(optimizer, iteration, mean_return, time.time() - start)
            append_row(log_dir / "progress.csv", row)
            print(
                f"[{iteration}] return {mean_return:.2f}, "
                f"best {row['best_return']:.2f}, "
                f"{row['env_steps']:,} env steps, {row['total_tokens']:,} tokens"
            )
            if budget_reached(row["env_steps"], config["max_env_steps"]):
                print("Environment-step budget reached")
                break
            if budget_reached(row["total_tokens"], config["max_total_tokens"]):
                print("Token budget reached")
                break
    finally:
        optimizer.task.close()

    print(f"Best return: {optimizer.best.mean_return:.2f}")
    return log_dir


def run_iteration(optimizer, iteration_dir):
    """Run one iteration, repeating it if, e.g., the LLM reply is malformed."""
    for attempt in range(1, MAX_ITERATION_ATTEMPTS + 1):
        try:
            return optimizer.step(iteration_dir)
        except Exception:
            if attempt == MAX_ITERATION_ATTEMPTS:
                raise
            traceback.print_exc()
            print(
                f"Repeating the iteration ({attempt}/{MAX_ITERATION_ATTEMPTS} failed)"
            )


def budget_reached(used, budget):
    return budget is not None and used >= budget


def progress_row(optimizer, iteration, mean_return, wall_time):
    llm = optimizer.llm.usage
    row = {
        "iteration": iteration,
        "return": mean_return,
        "best_return": optimizer.best.mean_return,
        "env_steps": optimizer.env_steps,
        "env_episodes": optimizer.env_episodes,
        "wall_seconds": round(wall_time, 2),
        "llm_seconds": round(llm.seconds, 2),
        "llm_prompt_tokens": llm.prompt_tokens,
        "llm_completion_tokens": llm.completion_tokens,
        "vlm_seconds": 0,
        "vlm_prompt_tokens": 0,
        "vlm_completion_tokens": 0,
        "total_tokens": llm.total_tokens,
    }
    if isinstance(optimizer, BMPS) and optimizer.vlm:
        vlm = optimizer.vlm.usage
        row["vlm_seconds"] = round(vlm.seconds, 2)
        row["vlm_prompt_tokens"] = vlm.prompt_tokens
        row["vlm_completion_tokens"] = vlm.completion_tokens
        row["total_tokens"] += vlm.total_tokens
    return row


def append_row(path, row):
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def save_history(optimizer, log_dir):
    """Write every evaluated policy, and the best one, as JSON."""

    def to_dict(evaluation):
        return {
            "return": evaluation.mean_return,
            "parameters": evaluation.parameters.tolist(),
        }

    history = [to_dict(evaluation) for evaluation in optimizer.history]
    (log_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (log_dir / "best_policy.json").write_text(
        json.dumps(to_dict(optimizer.best), indent=2), encoding="utf-8"
    )
