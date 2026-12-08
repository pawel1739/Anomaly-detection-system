import numpy as np
import pandas as pd


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError('Labels must be one-dimensional arrays of the same length')
    if not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all():
        raise ValueError('Labels must contain only 0 and 1, with no missing values')

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1_Score": f1_score,
    }


def main():
    expert_filename = "intel_expert_labeling_dataset.csv"
    algo_filename = "intel_labeling_dataset.csv"
    output_filename = "evaluation_metrics.csv"

    expert_df = pd.read_csv(expert_filename, sep=None, engine="python", index_col="Date", parse_dates=True)
    algo_df = pd.read_csv(algo_filename, sep=None, engine="python", index_col="Date", parse_dates=True)

    expert_df.sort_index(inplace=True)
    algo_df.sort_index(inplace=True)

    common_dates = expert_df.index.intersection(algo_df.index)
    expert_df = expert_df.loc[common_dates]
    algo_df = algo_df.loc[common_dates]

    print(f"\n[INFO] Analizowany okres ({len(common_dates)} dni): {common_dates.min().date()} -> {common_dates.max().date()}\n")

    algorithms = ["ZScore", "IQR", "LOF", "DBSCAN"]
    anomaly_types = ["Point", "Collective", "Contextual"]

    records = []

    for atype in anomaly_types:
        expert_col = f"Expert_{atype}"
        y_true = pd.to_numeric(expert_df[expert_col], errors="coerce").fillna(0).astype(int)
        positives = int(y_true.sum())
        negatives = len(y_true) - positives

        print("=" * 94)
        print(f"{atype.upper()} ANOMALIES | Ekspert -> Anomalie (1): {positives} | Norma (0): {negatives}")
        print("=" * 94)
        print(
            f"{'Algorithm':<10} | {'TP':>4} | {'TN':>4} | {'FP':>4} | {'FN':>4} | "
            f"{'Accuracy':>8} | {'Precision':>9} | {'Recall':>8} | {'Specificity':>11} | {'F1-Score':>8}"
        )
        print("-" * 94)

        for algo in algorithms:
            algo_col = f"{algo}_{atype}"
            y_pred = pd.to_numeric(algo_df[algo_col], errors="coerce").fillna(0).astype(int)

            metrics = calculate_metrics(y_true, y_pred)
            records.append({
                "Anomaly_Type": atype,
                "Algorithm": algo,
                **metrics,
            })

            print(
                f"{algo:<10} | {metrics['TP']:>4} | {metrics['TN']:>4} | {metrics['FP']:>4} | {metrics['FN']:>4} | "
                f"{metrics['Accuracy']:>8.4f} | {metrics['Precision']:>9.4f} | "
                f"{metrics['Recall']:>8.4f} | {metrics['Specificity']:>11.4f} | {metrics['F1_Score']:>8.4f}"
            )
        print()

    results_df = pd.DataFrame(records)
    results_df.to_csv(output_filename, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
