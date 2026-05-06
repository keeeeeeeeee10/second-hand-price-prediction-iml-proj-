import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = "cv_mae.csv"
OUT_BAR = "fig_oof_mae_bar.png"
OUT_BOX = "fig_fold_mae_boxplot.png"
OUT_LINE = "fig_fold_mae_line.png"
OUT_COMBINED = "fig_fold_mae_combined.png"
OUT_TEX = "table_oof_mae.tex"

def main():
    df = pd.read_csv(CSV_PATH)
    assert {"method", "fold", "mae"}.issubset(df.columns)

    # Summary: mean ± std (sample std, ddof=1)
    summary = (
        df.groupby("method")["mae"]
        .agg(mean="mean", std=lambda x: np.std(x, ddof=1), n="count")
        .reset_index()
    )
    # Keep an explicit order (edit if you want another order)
    order = ["Linear", "SVR", "MLP"]
    summary["method"] = pd.Categorical(summary["method"], categories=order, ordered=True)
    summary = summary.sort_values("method")

    # -------------------------
    # Figure 1: Bar + error bar
    # -------------------------
    plt.figure(figsize=(5.6, 3.6))
    x = np.arange(len(summary))
    plt.bar(x, summary["mean"].values, yerr=summary["std"].values, capsize=6)
    plt.xticks(x, summary["method"].values)
    plt.ylabel("OOF MAE (original price space)")
    plt.tight_layout()
    plt.savefig(OUT_BAR, dpi=300)
    plt.close()

    # -------------------------
    # Figure 2: Fold-wise boxplot (单独)
    # -------------------------
    plt.figure(figsize=(5.6, 3.6))
    data = [df.loc[df["method"] == m, "mae"].values for m in order]
    plt.boxplot(data, labels=order, showmeans=True)
    plt.ylabel("Fold-wise MAE (original price space)")
    plt.tight_layout()
    plt.savefig(OUT_BOX, dpi=300)
    plt.close()

    # -------------------------
    # Figure 3: Per-fold MAE line chart (单独)
    # -------------------------
    plt.figure(figsize=(6.4, 4.0))
    folds = sorted(df["fold"].unique())
    x_ticks = np.arange(1, len(folds) + 1)
    
    # 定义颜色和标记样式
    colors = {"Linear": "#1f77b4", "SVR": "#ff7f0e", "MLP": "#2ca02c"}
    markers = {"Linear": "o", "SVR": "s", "MLP": "^"}
    linestyles = {"Linear": "-", "SVR": "--", "MLP": "-"}
    
    for method in order:
        method_data = df[df["method"] == method].sort_values("fold")
        mae_values = method_data["mae"].values
        plt.plot(
            x_ticks, mae_values,
            label=method,
            color=colors[method],
            marker=markers[method],
            linestyle=linestyles[method],
            linewidth=2,
            markersize=8,
            markerfacecolor='white',
            markeredgewidth=2
        )
    
    plt.xlabel("Fold", fontsize=12)
    plt.ylabel("MAE (original price space)", fontsize=12)
    plt.xticks(x_ticks, [f"Fold {f}" for f in folds])
    plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(OUT_LINE, dpi=300)
    plt.close()

    # -------------------------
    # Figure 4: Combined subplot (Boxplot + Line chart)
    # -------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.0))
    
    # 左图：箱线图
    data = [df.loc[df["method"] == m, "mae"].values for m in order]
    ax1.boxplot(data, labels=order, showmeans=True)
    ax1.set_ylabel("Fold-wise MAE (original price space)", fontsize=11)
    ax1.set_title("(a) Boxplot", fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 右图：折线图
    folds = sorted(df["fold"].unique())
    x_ticks = np.arange(1, len(folds) + 1)
    
    for method in order:
        method_data = df[df["method"] == method].sort_values("fold")
        mae_values = method_data["mae"].values
        ax2.plot(
            x_ticks, mae_values,
            label=method,
            color=colors[method],
            marker=markers[method],
            linestyle=linestyles[method],
            linewidth=2,
            markersize=8,
            markerfacecolor='white',
            markeredgewidth=2
        )
    
    ax2.set_xlabel("Fold", fontsize=11)
    ax2.set_ylabel("MAE (original price space)", fontsize=11)
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels([f"Fold {f}" for f in folds])
    ax2.legend(loc='best', frameon=True, fancybox=True, shadow=True, fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_title("(b) Per-fold Line Chart", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUT_COMBINED, dpi=300)
    plt.close()

    # -------------------------
    # LaTeX table (mean ± std)
    # -------------------------
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{OOF MAE (mean $\pm$ std) across 5-fold cross-validation in the original price space.}")
    lines.append(r"\label{tab:oof_mae}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(r"Method & OOF MAE (mean$\pm$std) & Notes \\")
    lines.append(r"\midrule")
    # Notes: adjust to your actual setting
    note_map = {
        "Linear": r"Ridge + Polynomial features",
        "SVR": r"RBF kernel; trained on $\log(1+y)$; subsample per fold",
        "MLP": r"Embeddings + Residual MLP; Box--Cox; OOF from checkpoints",
    }
    for _, row in summary.iterrows():
        m = row["method"]
        mean = row["mean"]
        std = row["std"]
        lines.append(f"{m} & {mean:.2f} $\\pm$ {std:.2f} & {note_map.get(m, '')} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Saved:", OUT_BAR, OUT_BOX, OUT_LINE, OUT_COMBINED, OUT_TEX)
    print(summary)

if __name__ == "__main__":
    main()
