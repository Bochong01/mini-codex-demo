"""Minimal linear-regression training experiment using only the standard library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    num_steps = config.get("num_steps")
    lr = config.get("lr")
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps <= 0:
        raise ValueError("config field 'num_steps' must be a positive integer")
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or lr <= 0:
        raise ValueError("config field 'lr' must be a positive number")
    return config


def train(num_steps: int, lr: float) -> tuple[float, float, float, float]:
    """Fit y = w*x + b to samples generated from y = 2*x + 1."""
    xs = [float(x) for x in range(-5, 6)]
    ys = [2.0 * x + 1.0 for x in xs]
    w = 0.0
    b = 0.0
    sample_count = len(xs)
    step_losses: list[float] = []

    for _ in range(num_steps):
        errors = [w * x + b - y for x, y in zip(xs, ys)]
        step_losses.append(sum(error**2 for error in errors) / sample_count)
        grad_w = 2.0 * sum(error * x for error, x in zip(errors, xs)) / sample_count
        grad_b = 2.0 * sum(errors) / sample_count
        w -= lr * grad_w
        b -= lr * grad_b

    final_loss = sum((w * x + b - y) ** 2 for x, y in zip(xs, ys)) / sample_count
    mean_loss = sum(step_losses) / len(step_losses)
    return w, b, final_loss, mean_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny y = 2x + 1 model.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--out", type=Path, help="Override the output path from config")
    args = parser.parse_args()

    config = load_config(args.config)
    num_steps = config["num_steps"]
    lr = float(config["lr"])
    final_w, final_b, final_loss, mean_loss = train(num_steps, lr)

    result = {
        "final_w": final_w,
        "final_b": final_b,
        "final_loss": final_loss,
        "mean_loss": mean_loss,
        "num_steps": num_steps,
        "lr": lr,
    }
    output_path = args.out or Path(config.get("output_path", "outputs/result.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")

    print(json.dumps(result, indent=2))
    print(f"Saved result to {output_path}")


if __name__ == "__main__":
    main()
