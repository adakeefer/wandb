"""Run a synthetic Hydra/W&B exercise with no account or network service.

Install wandb and hydra-core, then run this file. The printed directory holds
the finished offline runs. All counts and shares describe a toy simulation.
"""

import json
import random
from pathlib import Path
from tempfile import mkdtemp

import wandb
from hydra import compose, initialize_config_dir


def record(out, run_id, seed, *, enabled=True, artifacts=False, resume=None):
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parent), version_base=None
    ):
        recipe = compose(
            config_name="recipe",
            overrides=[
                f"run.seed={seed}",
                f"ensemble.enabled={enabled}",
                f"ensemble.log_artifacts={artifacts}",
            ],
        )
    if not recipe.ensemble.enabled:
        return

    rng = random.Random(recipe.run.seed)
    with wandb.init(
        mode="offline",
        dir=out,
        project=recipe.ensemble.project,
        id=run_id,
        name=f"repeatability-{run_id}",
        resume=resume,
        notes=recipe.ensemble.notes,
        config={"seed": recipe.run.seed},
    ) as run:
        assert run.notes == "Synthetic repeatability check"
        remaining = 12
        counts = []
        for iteration in range(3):
            remaining -= rng.randint(0, min(4, remaining))
            counts.append(remaining)
            run.log(
                {"iteration": iteration, "phase": "repair", "flagged_cells": remaining}
            )
        share = remaining / 12
        run.summary["final_share"] = share
        if recipe.ensemble.log_artifacts:
            result = out / f"{run_id}.json"
            result.write_text(json.dumps({"final_share": share}) + "\n")
            artifact = wandb.Artifact(f"output-{run_id}", type="simulation-output")
            artifact.add_file(str(result))
            run.log_artifact(artifact)
        return counts, share


def main():
    out = Path(mkdtemp(prefix="wandb-simulation-"))
    record(out, "disabled", 41, enabled=False)
    assert not list(out.rglob("*.wandb"))
    first = record(out, "control-1", 41, artifacts=True)
    repeat = record(out, "control-2", 41)
    variant = record(out, "variant", 42)
    assert first == repeat
    assert variant != first
    with wandb.init(
        mode="offline",
        dir=out,
        project="simulation-sandbox",
        id="comparison",
        job_type="comparison",
    ) as analysis:
        delta = abs(first[1] - variant[1])
        analysis.log(
            {"same_seed_delta": abs(first[1] - repeat[1]), "changed_seed_delta": delta}
        )
    assert len(list(out.rglob("*.wandb"))) == 4
    # Exercise the same job ID as a second worker attempt.
    record(out, "control-1", 41, resume="allow")
    retries = sorted(out.rglob("run-control-1.wandb"))
    print(
        json.dumps(
            {
                "directory": str(out),
                "sdk": wandb.__version__,
                "seed_41_counts": first[0],
                "seed_42_counts": variant[0],
                "same_seed_delta": 0,
                "changed_seed_delta": delta,
                "offline_files_for_retried_id": len(retries),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
