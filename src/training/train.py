"""Training entrypoint built on HF Trainer.

Reads a YAML config (see ``configs/baseline_rubert.yaml``), tokenizes CoAT,
fine-tunes a sequence-classification head on the chosen encoder and saves the
best checkpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.data.dataset import TokenizeConfig, build_tokenizer, encode
from src.data.loader import (
    ID2LABEL,
    LABEL2ID,
    LoadConfig,
    load_coat,
    num_labels,
    split_for_training,
)
from src.evaluation.metrics import compute_metrics
from src.utils.seed import seed_everything


@dataclass
class RunConfig:
    raw: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: Path) -> "RunConfig":
        with path.open() as f:
            return cls(raw=yaml.safe_load(f))

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


def _build_model(backbone: str, task: str, dropout: float):
    n = num_labels(task)
    kwargs: dict[str, Any] = {"num_labels": n, "hidden_dropout_prob": dropout}
    if task == "multiclass":
        kwargs["id2label"] = ID2LABEL
        kwargs["label2id"] = LABEL2ID
    return AutoModelForSequenceClassification.from_pretrained(backbone, **kwargs)


def run(config_path: Path) -> dict[str, float]:
    cfg = RunConfig.from_yaml(config_path)
    seed_everything(cfg["seed"])

    task = cfg["task"]["name"]

    # 1. Data
    dsd = load_coat(LoadConfig(task=task, cache_dir=Path(cfg["data"]["cache_dir"])))
    # The official `test` split has no labels — drop it and re-split:
    #   * carve inner validation from train (stratified) for model selection,
    #   * promote the official `validation` to be our held-out test.
    dsd = split_for_training(
        dsd,
        inner_val_size=float(cfg["data"].get("inner_val_size", 0.1)),
        seed=cfg["seed"],
        task=task,
    )
    # Optional sub-sampling for smoke tests — keeps debug runs cheap.
    train_subsample = cfg["data"].get("train_subsample")
    if train_subsample:
        dsd["train"] = dsd["train"].shuffle(seed=cfg["seed"]).select(range(train_subsample))
        dsd["validation"] = dsd["validation"].select(
            range(min(len(dsd["validation"]), max(200, train_subsample // 10)))
        )
    test_subsample = cfg["data"].get("test_subsample")
    if test_subsample:
        dsd["test"] = dsd["test"].select(range(min(len(dsd["test"]), test_subsample)))
    tok_cfg = TokenizeConfig(
        backbone=cfg["model"]["backbone"],
        max_length=cfg["data"]["max_length"],
        truncation=cfg["data"]["truncation"],
    )
    tokenizer = build_tokenizer(tok_cfg)
    dsd = encode(dsd, tokenizer, tok_cfg, task=task)

    # 2. Model
    model = _build_model(
        backbone=cfg["model"]["backbone"],
        task=task,
        dropout=cfg["model"]["dropout"],
    )

    # 3. Trainer
    t = cfg["training"]
    args = TrainingArguments(
        output_dir=t["output_dir"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 1),
        learning_rate=float(t["learning_rate"]),
        weight_decay=t.get("weight_decay", 0.0),
        warmup_ratio=t.get("warmup_ratio", 0.0),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        fp16=t.get("fp16", False),
        bf16=t.get("bf16", False),
        eval_strategy=t.get("evaluation_strategy", "epoch"),
        save_strategy=t.get("save_strategy", "epoch"),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        metric_for_best_model=t.get("metric_for_best_model", "eval_accuracy"),
        greater_is_better=t.get("greater_is_better", True),
        logging_steps=t.get("logging_steps", 50),
        save_total_limit=t.get("save_total_limit", 2),
        report_to=t.get("report_to", "none"),
        dataloader_num_workers=t.get("dataloader_num_workers", 0),
        optim=t.get("optim", "adamw_torch"),
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        seed=cfg["seed"],
        run_name=cfg["experiment_name"],
    )

    # transformers 4.46+ replaced ``tokenizer=`` with ``processing_class=``.
    # On older versions either form works; on newer ones only the new name
    # is accepted. We probe at runtime to stay compatible with both.
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=dsd["train"],
        eval_dataset=dsd["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    import inspect
    sig = inspect.signature(Trainer.__init__)
    if "processing_class" in sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    # Auto-resume: if there's any ``checkpoint-*`` under ``output_dir`` from
    # a prior run, pick it up. This is critical for Kaggle's 12h session
    # cap and for any flaky GPU run — we don't restart from epoch 0.
    output_dir = Path(args.output_dir)
    last_ckpt: str | None = None
    if cfg["training"].get("resume_from_latest", True) and output_dir.exists():
        candidates = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if candidates:
            last_ckpt = str(candidates[-1])
            print(f"resume_from_latest: {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    # Final eval on test
    test_metrics = trainer.evaluate(eval_dataset=dsd["test"], metric_key_prefix="test")
    out = Path(t["output_dir"]) / "final_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    return test_metrics
