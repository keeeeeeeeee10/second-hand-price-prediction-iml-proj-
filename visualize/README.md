# Visualization Module

This module provides comprehensive visualization tools for analyzing the MLP model performance and data characteristics.

## Structure

- `visualize_price_transformation.py`: Price distribution before/after Box-Cox transformation
- `visualize_feature_price_relationship.py`: Relationships between key features and price
- `visualize_data_cleaning.py`: Data cleaning steps and their impact
- `visualize_model_performance.py`: Model evaluation metrics and residual analysis

## Usage

### Option 1: Run all visualizations

```python
from visualize.run_visualizations import main
main()
```

### Option 2: Run individual visualizations

```python
import pandas as pd
from visualize import (
    plot_price_transformation,
    plot_feature_price_relationship,
    plot_data_cleaning,
    plot_model_performance
)

# Load your data
train_df = pd.read_csv("path/to/train.csv", sep=' ')

# A. Price transformation
plot_price_transformation(
    train_df, 
    boxcox_lambda=0.081, 
    boxcox_shift=1, 
    output_dir='./pictures',
    price_is_transformed=False  # Set True if price is already Box-Cox transformed
)

# B. Feature-price relationships
plot_feature_price_relationship(
    train_df, 
    output_dir='./pictures'
)

# C. Data cleaning
train_df_original = pd.read_csv("path/to/original_train.csv", sep=' ')
train_df_cleaned = pd.read_csv("path/to/cleaned_train.csv", sep=' ')
plot_data_cleaning(
    train_df_original, 
    train_df_cleaned, 
    output_dir='./pictures'
)

# D. Model performance
y_true = ...  # Ground truth (original space)
y_pred = ...  # Predictions (original space)
oof_pred = ...  # OOF predictions (optional)
plot_model_performance(
    y_true, 
    y_pred, 
    oof_pred=oof_pred, 
    output_dir='./pictures'
)
```

## Output

All visualizations are saved to `./pictures/` directory:

- `A_price_transformation.png`: Price distribution and Box-Cox transformation analysis
- `B_feature_price_relationship.png`: Feature-price relationship plots
- `C_data_cleaning.png`: Data cleaning impact visualization
- `D_model_performance.png`: Model evaluation and residual analysis
- `E_cv_stability.png`: Cross-validation stability (OOF residuals and multi-seed MAE)
- `F_ema_ensemble_contribution.png`: EMA and ensemble contribution analysis
- `G_feature_importance.png`: Feature importance (Permutation Importance Top-20)
- `H_ablation_study.png`: Feature engineering ablation study

## Additional Visualizations

### G. Feature Importance

Run separately:
```bash
python visualize/run_feature_importance.py
```

This script:
- Loads a trained model from checkpoints
- Calculates permutation importance for all features
- Generates Top-20 feature importance bar chart
- Saves results to `G_feature_importance.png` and `G_feature_importance.csv`

**Note**: This may take a while as it requires multiple model predictions with permuted features.

### H. Ablation Study

Run separately:
```bash
python visualize/run_ablation_study.py
```

This script:
- Trains models with incremental feature sets:
  1. Baseline (num+cate only)
  2. + Time Features
  3. + Log Features (log_power, log_kilometer)
  4. + Per-Year Features (power_per_year, km_per_year)
  5. + Name Freq
  6. + Box-Cox Target Transformation
- Generates ablation study visualization showing MAE improvement
- Saves results to `H_ablation_study.png` and `H_ablation_study.csv`

**Note**: This requires retraining models, so it will take significant time.

## Requirements

- matplotlib
- seaborn
- numpy
- pandas
- scipy
- statsmodels (for LOWESS smoothing)

