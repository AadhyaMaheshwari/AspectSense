# Small helpers and the Weights and Biases logger.

import os, random
import numpy as np
import config


# Fixes the random seeds.
def set_seed(seed=config.SEED):
    random.seed(seed); np.random.seed(seed)


# Creates the results and models folders.
def ensure_dirs():
    for d in (config.RESULTS_DIR, config.MODELS_DIR):
        os.makedirs(d, exist_ok=True)


# Wrapper around Weights and Biases. If W&B is not available the experiments still run.
class Tracker:
    def __init__(self):
        self.run = None
        self.wandb = None

    def start(self, name, cfg, group=None, tags=None):
        if not config.USE_WANDB or config.WANDB_MODE == "disabled":
            return self
        try:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(project=config.WANDB_PROJECT, entity=config.WANDB_ENTITY,
                                  name=name, group=group, tags=tags or [], config=cfg,
                                  reinit=True, mode=config.WANDB_MODE)
        # Never stop an experiment just because logging failed.
        except Exception as e:
            print("  [W&B disabled]", str(e)[:100]); self.run = None
        return self

    def log(self, d, step=None):
        if self.run is not None:
            self.run.log(d, step=step) if step is not None else self.run.log(d)

    def summary(self, d):
        if self.run is not None:
            for k, v in d.items(): self.run.summary[k] = v

    def log_table(self, name, df):
        if self.run is not None:
            self.run.log({name: self.wandb.Table(dataframe=df)})

    def log_image(self, name, path):
        if self.run is not None:
            self.run.log({name: self.wandb.Image(path)})

    def finish(self):
        if self.run is not None:
            self.run.finish(); self.run = None


# Logs one W&B run per model, with one point for each split.
def log_experiment_to_wandb(df_rows, extras=None, group="experiments"):
    import pandas as pd
    if not config.USE_WANDB or config.WANDB_MODE == "disabled":
        return
    for (exp, model), g in df_rows.groupby(["experiment", "model"], sort=False):
        cfg = {"experiment": exp, "model": model}
        for c in ("C", "class_weight", "n_iter", "gate_floor"):
            if c in g.columns and g[c].notna().any():
                cfg[c] = str(g[c].dropna().iloc[0])
        t = Tracker().start(f"{exp}|{model}", cfg, group=group, tags=[exp])
        for k, (_, r) in enumerate(g.sort_values("seed").iterrows()):
            t.log({m: float(r[m]) for m in ("accuracy", "precision", "recall", "macro_f1", "weighted_f1")}, step=k)
        t.summary({f"mean_{m}": float(g[m].mean()) for m in ("accuracy", "precision", "recall", "macro_f1", "weighted_f1")})
        t.finish()
