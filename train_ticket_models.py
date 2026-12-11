from __future__ import annotations

import argparse
from pathlib import Path

from analytics import load_datasets
from ticket_intelligence import save_ticket_model_report

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark TF-IDF and PyTorch support ticket priority models."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "ticket_models",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--transformer-model",
        help="Optional local model path or Hugging Face model id (e.g. distilbert-base-uncased).",
    )
    parser.add_argument(
        "--glove-path",
        type=Path,
        help="Optional local GloVe text vectors file for vocabulary-coverage exploration.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    datasets = load_datasets()
    if "tickets" not in datasets:
        raise ValueError("The support ticket CSV was not found.")
    report = save_ticket_model_report(
        datasets["tickets"],
        args.output_dir.resolve(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        transformer_model=args.transformer_model,
        glove_path=args.glove_path,
    )
    majority = report["holdout_majority_baseline"]
    print(
        f"Holdout majority baseline: class={majority['class']}, "
        f"accuracy={majority['accuracy']:.3f}, macro-F1={majority['macro_f1']:.3f}"
    )
    for model_name, metrics in report["models"].items():
        print(
            f"{model_name}: macro-F1={metrics['macro_f1']:.3f}, "
            f"macro ROC-AUC={metrics['macro_roc_auc_ovr']:.3f}"
        )
    print(f"Benchmark report: {args.output_dir.resolve() / 'ticket_model_benchmark.json'}")


if __name__ == "__main__":
    main()
