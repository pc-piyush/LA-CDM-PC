import json
import os

import hydra
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from transformers import set_seed

from src.trainer.callbacks import CollapseGuardCallback
from src.trainer.cdm_grpo_trainer import CDMGRPOTrainer
from src.utils.setup import (
    setup_wandb,
    load_model,
    prepare_dataset,
    prepare_environment,
    prepare_reward_functions,
    prepare_conf_cal_reward_func,
    configure_grpo,
)

_VAL_KEYS = ("eval_all/macro_f1", "eval_all/accuracy", "eval_none_fraction",
             "eval_avg_num_tests", "eval_avg_diagnostic_cost", "eval_end_format_error",
             "eval_lenient_rescued")


def write_selection_summary(trainer, cfg, output_dir: str) -> None:
    """Record which checkpoint validation picked, plus the validation curve (aggregates only)."""
    state = trainer.state
    history = [{"step": e.get("step"), **{k: e[k] for k in _VAL_KEYS if k in e}}
               for e in state.log_history if "eval_none_fraction" in e]
    collapsed = os.path.join(output_dir, "COLLAPSED.json")
    summary = {
        "metric_for_best_model": cfg.training.metric_for_best_model,
        "load_best_model_at_end": bool(cfg.training.load_best_model_at_end),
        "best_model_checkpoint": state.best_model_checkpoint,
        "best_metric": state.best_metric,
        "final_global_step": state.global_step,
        "collapsed": json.load(open(collapsed)) if os.path.exists(collapsed) else None,
        "validation_history": history,
    }
    with open(os.path.join(output_dir, "selection.json"), "w") as f:
        json.dump(summary, f, indent=2)


@hydra.main(config_path="../configs", config_name="defaults")
def main(cfg: DictConfig):
    set_seed(cfg.training.seed)

    setup_wandb(cfg)
    cfg.training.output_dir = HydraConfig.get().runtime.output_dir

    # Data, environment, rewards
    datasets = {split: prepare_dataset(cfg, split) for split in ("train", "val")}
    environment = prepare_environment(cfg)
    reward_functions = prepare_reward_functions(cfg)
    conf_cal_reward_func = prepare_conf_cal_reward_func(cfg)

    # Model and trainer config
    model = load_model(cfg)
    grpo_config = configure_grpo(cfg)

    callbacks = []
    guard = cfg.training.get("collapse_guard", None)
    if guard is not None and guard.get("enabled", False):
        callbacks.append(CollapseGuardCallback(
            max_none_fraction=guard.max_none_fraction, patience=guard.patience, stop=guard.stop,
        ))

    trainer = CDMGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        environment=environment,
        reward_funcs=reward_functions,
        conf_cal_reward_func=conf_cal_reward_func,
        loss_type=cfg.training.loss_type,
        loss_schedule=cfg.training.loss_schedule if hasattr(cfg.training, "loss_schedule") else None,
        scale_rewards=cfg.training.get("scale_rewards", True),
        callbacks=callbacks or None,
    )

    trainer.train(resume_from_checkpoint=cfg.training.get("resume_from_checkpoint", None))
    # With load_best_model_at_end=true the adapter saved here is the validation-selected one;
    # the last step's adapter stays in checkpoint-<final step>.
    trainer.save_model(cfg.training.output_dir)
    if trainer.accelerator.is_main_process:
        write_selection_summary(trainer, cfg, cfg.training.output_dir)
    wandb.finish()


if __name__ == "__main__":
    main()
