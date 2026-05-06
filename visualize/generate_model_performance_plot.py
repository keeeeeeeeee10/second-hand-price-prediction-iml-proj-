"""
Standalone script to generate model performance visualization (D)
This script should be run after training to visualize model predictions
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.special import inv_boxcox

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from visualize.visualize_model_performance import plot_model_performance
from utils.logger import logger


def generate_from_training_results(
    train_df_split_path=None,
    val_df_split_path=None,
    predictions_path=None,
    boxcox_lambda=None,
    boxcox_shift=1,
    output_dir='./pictures'
):
    """
    Generate model performance plots from saved training results
    
    Parameters:
    -----------
    train_df_split_path : str, optional
        Path to saved training split dataframe
    val_df_split_path : str, optional
        Path to saved validation split dataframe
    predictions_path : str, optional
        Path to saved predictions (numpy .npy file or pickle)
    boxcox_lambda : float, optional
        Box-Cox lambda parameter
    boxcox_shift : float, default=1
        Box-Cox shift parameter
    output_dir : str, default='./pictures'
        Output directory for plots
    """
    logger.info("Generating model performance visualization from training results...")
    
    # Try to load from config if not provided
    if boxcox_lambda is None:
        try:
            from config import config
            boxcox_lambda = config.get('boxcox_lambda')
            boxcox_shift = config.get('boxcox_shift', 1)
            logger.info(f"Loaded Box-Cox parameters from config: lambda={boxcox_lambda}, shift={boxcox_shift}")
        except:
            logger.warning("Could not load Box-Cox parameters. Please provide them manually.")
            return
    
    if boxcox_lambda is None:
        logger.error("Box-Cox lambda is required but not provided!")
        return
    
    # Load data
    # Note: This is a template - you need to adapt based on how you save predictions
    logger.info("Please provide predictions data.")
    logger.info("You can modify this script to load from your saved predictions.")
    
    return


def generate_from_variables(
    y_true, 
    y_pred, 
    oof_pred=None, 
    output_dir='./pictures'
):
    """
    Generate model performance plots directly from prediction variables
    
    Parameters:
    -----------
    y_true : np.ndarray or pd.Series
        Ground truth values (original space, after inverse Box-Cox)
    y_pred : np.ndarray or pd.Series
        Predicted values (original space, after inverse Box-Cox)
    oof_pred : np.ndarray or pd.Series, optional
        Out-of-fold predictions (original space, after inverse Box-Cox)
    output_dir : str, default='./pictures'
        Output directory for plots
    """
    logger.info("Generating model performance visualization...")
    
    try:
        plot_model_performance(y_true, y_pred, oof_pred=oof_pred, output_dir=output_dir)
        logger.info("Model performance visualization generated successfully!")
    except Exception as e:
        logger.error(f"Failed to generate model performance plots: {e}")
        raise


if __name__ == "__main__":
    """
    Example usage:
    
    # Option 1: Direct call with variables (after training)
    import numpy as np
    from scipy.special import inv_boxcox
    
    # Assuming you have these from training:
    # - mlp_train_pre_eval (Box-Cox space predictions)
    # - mlp_oof_pre (Box-Cox space OOF predictions)
    # - full_train_df['price'] (Box-Cox space ground truth)
    # - boxcox_lambda, boxcox_shift
    
    boxcox_lambda = 0.081  # Your lambda value
    boxcox_shift = 1
    
    # Inverse transform to original space
    y_true = inv_boxcox(full_train_df['price'].values, boxcox_lambda) - boxcox_shift
    y_pred = inv_boxcox(mlp_train_pre_eval, boxcox_lambda) - boxcox_shift
    oof_pred = inv_boxcox(mlp_oof_pre, boxcox_lambda) - boxcox_shift
    
    # Generate plots
    generate_from_variables(y_true, y_pred, oof_pred=oof_pred)
    """
    
    logger.info("=" * 60)
    logger.info("Model Performance Visualization Generator")
    logger.info("=" * 60)
    logger.info("")
    logger.info("This script generates D. Model Performance visualizations.")
    logger.info("")
    logger.info("Usage:")
    logger.info("  1. Import this module in your training script")
    logger.info("  2. After training, call generate_from_variables() with your predictions")
    logger.info("")
    logger.info("Example:")
    logger.info("  from visualize.generate_model_performance_plot import generate_from_variables")
    logger.info("  from scipy.special import inv_boxcox")
    logger.info("  ")
    logger.info("  # After training, you have:")
    logger.info("  # mlp_train_pre_eval, mlp_oof_pre, full_train_df['price']")
    logger.info("  # boxcox_lambda, boxcox_shift")
    logger.info("  ")
    logger.info("  y_true = inv_boxcox(full_train_df['price'], boxcox_lambda) - boxcox_shift")
    logger.info("  y_pred = inv_boxcox(mlp_train_pre_eval, boxcox_lambda) - boxcox_shift")
    logger.info("  oof_pred = inv_boxcox(mlp_oof_pre, boxcox_lambda) - boxcox_shift")
    logger.info("  ")
    logger.info("  generate_from_variables(y_true, y_pred, oof_pred=oof_pred)")
    logger.info("")

