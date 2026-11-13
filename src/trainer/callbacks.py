"""Training callbacks added for round 3."""

import json
import logging
import os

from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class CollapseGuardCallback(TrainerCallback):
    """Detect the "no diagnosis" collapse from the periodic validation runs.

    After each evaluation, reads ``eval_none_fraction`` (share of validation patients left without a
    diagnosis). If it exceeds ``max_none_fraction`` for ``patience`` consecutive evaluations, the run
    is marked collapsed: ``COLLAPSED.json`` is written to the output folder and, with ``stop=True``,
    training stops. The checkpoint used afterwards is still the one chosen by validation
    (``metric_for_best_model``), which a collapsed checkpoint cannot win because undiagnosed
    patients count as errors.

    The strike count is rebuilt from ``state.log_history`` at the start of training, so a run
    resumed after a Slurm timeout keeps its history.
    """

    def __init__(self, max_none_fraction: float = 0.5, patience: int = 2, stop: bool = True) -> None:
        self.max_none_fraction = float(max_none_fraction)
        self.patience = int(patience)
        self.stop = bool(stop)
        self.strikes = 0
        self.triggered_step = None

    def _update(self, step: int, none_fraction: float) -> bool:
        self.strikes = self.strikes + 1 if none_fraction > self.max_none_fraction else 0
        if self.strikes >= self.patience and self.triggered_step is None:
            self.triggered_step = step
            return True
        return False

    def on_train_begin(self, args, state, control, **kwargs):
        self.strikes, self.triggered_step = 0, None
        for entry in state.log_history:
            if "eval_none_fraction" in entry:
                self._update(entry.get("step", 0), entry["eval_none_fraction"])
        if self.triggered_step is not None:
            # hpg/20_train.sbatch does not resume a run that has DONE; this only warns.
            logger.warning(f"[collapse-guard] resumed run had already collapsed at step {self.triggered_step}")
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        nf = (metrics or {}).get("eval_none_fraction")
        if nf is None:
            return control
        if self._update(state.global_step, nf):
            msg = (f"[collapse-guard] validation none_fraction > {self.max_none_fraction} for "
                   f"{self.patience} consecutive evaluations (step {state.global_step}, now {nf:.3f})")
            print(msg, flush=True)   # stdout: lands in the Slurm log next to the training output
            if state.is_world_process_zero:
                os.makedirs(args.output_dir, exist_ok=True)
                with open(os.path.join(args.output_dir, "COLLAPSED.json"), "w") as f:
                    json.dump({"step": state.global_step, "eval_none_fraction": nf,
                               "max_none_fraction": self.max_none_fraction, "patience": self.patience,
                               "stopped": self.stop}, f, indent=2)
            if self.stop:
                control.should_training_stop = True
        return control
