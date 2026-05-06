"""
Helper functions to extract training metrics from checkpoints, logs, or training results
"""

import os
import re
import json
import torch
import numpy as np
from pathlib import Path


def extract_mae_from_logs(log_file_path):
    """
    Extract MAE information from training logs
    
    Parameters:
    -----------
    log_file_path : str
        Path to log file
        
    Returns:
    --------
    dict : Extracted metrics including fold_maes, seed_maes, etc.
    """
    metrics = {
        'fold_maes': {},
        'seed_maes': {},
        'ema_comparison': {}
    }
    
    if not os.path.exists(log_file_path):
        return metrics
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract fold MAEs: "Fold X/5" followed by MAE
        fold_pattern = r'Fold (\d+)/\d+.*?Val MAE.*?(\d+\.\d+)'
        fold_matches = re.findall(fold_pattern, content)
        if fold_matches:
            for fold_idx, mae in fold_matches:
                fold_idx = int(fold_idx) - 1  # Convert to 0-based
                if 'fold_maes' not in metrics:
                    metrics['fold_maes'] = []
                if len(metrics['fold_maes']) <= fold_idx:
                    metrics['fold_maes'].extend([None] * (fold_idx + 1 - len(metrics['fold_maes'])))
                metrics['fold_maes'][fold_idx] = float(mae)
        
        # Extract seed MAEs: "Seed X Val MAE (holdout): Y"
        seed_pattern = r'Seed (\d+) Val MAE.*?(\d+\.\d+)'
        seed_matches = re.findall(seed_pattern, content)
        for seed, mae in seed_matches:
            metrics['seed_maes'][int(seed)] = float(mae)
        
        # Extract "All fold Val MAEs" pattern (multiple formats)
        all_folds_patterns = [
            r'All fold Val MAEs:\s*\[([\d\.,\s]+)\]',
            r'All fold Val MAEs\s*\[([\d\.,\s]+)\]',
            r'fold Val MAEs.*?\[([\d\.,\s]+)\]'
        ]
        for pattern in all_folds_patterns:
            all_folds_match = re.search(pattern, content)
            if all_folds_match:
                maes_str = all_folds_match.group(1)
                try:
                    maes = [float(x.strip()) for x in maes_str.split(',')]
                    if len(maes) > 0:
                        metrics['fold_maes'] = maes
                        break
                except:
                    pass
        
    except Exception as e:
        print(f"Warning: Could not parse log file {log_file_path}: {e}")
    
    return metrics


def extract_mae_from_checkpoints(checkpoint_dir, n_folds=5):
    """
    Try to extract MAE from checkpoint files (if saved in checkpoint)
    
    Parameters:
    -----------
    checkpoint_dir : str
        Directory containing checkpoint files
    n_folds : int
        Number of folds
        
    Returns:
    --------
    dict : Extracted metrics
    """
    metrics = {
        'fold_maes': [],
        'seed_maes': {},
        'ema_comparison': {}
    }
    
    for fold_idx in range(n_folds):
        checkpoint_path = os.path.join(checkpoint_dir, f'model_fold_{fold_idx}.pth')
        if os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                # Check if MAE is saved in checkpoint
                if 'val_mae' in checkpoint:
                    metrics['fold_maes'].append(checkpoint['val_mae'])
                elif 'metrics' in checkpoint and 'val_mae' in checkpoint['metrics']:
                    metrics['fold_maes'].append(checkpoint['metrics']['val_mae'])
            except:
                pass
    
    return metrics


def parse_mae_from_output_file(output_file_path):
    """
    Parse MAE information from output file (like MAE.out)
    
    Parameters:
    -----------
    output_file_path : str
        Path to output file
        
    Returns:
    --------
    dict : Extracted metrics
    """
    metrics = {
        'fold_maes': {},
        'seed_maes': {},
        'ema_comparison': {}
    }
    
    if not os.path.exists(output_file_path):
        return metrics
    
    try:
        with open(output_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Look for fold MAEs
        for line in lines:
            # Pattern: "All fold Val MAEs: [0.2494, 0.2654, ...]"
            if 'All fold Val MAEs:' in line or 'All fold Val MAEs' in line:
                # Try to extract the list
                maes_str_match = re.search(r'\[([\d\.,\s]+)\]', line)
                if maes_str_match:
                    maes_str = maes_str_match.group(1)
                    maes = [float(x.strip()) for x in maes_str.split(',')]
                    metrics['fold_maes'] = maes
                else:
                    # Try alternative format
                    try:
                        maes_str = line.split('[')[1].split(']')[0]
                        maes = [float(x.strip()) for x in maes_str.split(',')]
                        metrics['fold_maes'] = maes
                    except:
                        pass
            
            # Pattern: "Seed X Val MAE (holdout): Y" or "Seed X Val MAE: Y"
            seed_match = re.search(r'Seed\s+(\d+).*?Val MAE.*?(\d+\.\d+)', line)
            if seed_match:
                seed = int(seed_match.group(1))
                mae = float(seed_match.group(2))
                metrics['seed_maes'][seed] = mae
            
            # Pattern: "Best fold: X, Val MAE: Y"
            best_fold_match = re.search(r'Best fold.*?Val MAE.*?(\d+\.\d+)', line)
            if best_fold_match:
                mae = float(best_fold_match.group(1))
                if 'best_fold_mae' not in metrics:
                    metrics['best_fold_mae'] = mae
        
    except Exception as e:
        print(f"Warning: Could not parse output file {output_file_path}: {e}")
    
    return metrics


def collect_training_metrics(checkpoint_dir='./checkpoints', log_file=None, output_file=None):
    """
    Collect training metrics from various sources
    
    Parameters:
    -----------
    checkpoint_dir : str
        Directory containing checkpoints
    log_file : str, optional
        Path to log file
    output_file : str, optional
        Path to output file (like MAE.out)
        
    Returns:
    --------
    dict : Collected metrics
    """
    all_metrics = {
        'fold_maes': None,
        'seed_maes': {},
        'ema_comparison': {}
    }
    
    # Try to extract from output file first (most reliable)
    if output_file and os.path.exists(output_file):
        metrics = parse_mae_from_output_file(output_file)
        if metrics['fold_maes']:
            all_metrics['fold_maes'] = metrics['fold_maes']
        all_metrics['seed_maes'].update(metrics['seed_maes'])
    
    # Try to extract from log file
    if log_file and os.path.exists(log_file):
        metrics = extract_mae_from_logs(log_file)
        if metrics['fold_maes'] and all_metrics['fold_maes'] is None:
            all_metrics['fold_maes'] = metrics['fold_maes']
        all_metrics['seed_maes'].update(metrics['seed_maes'])
    
    # Try to extract from checkpoints
    if os.path.exists(checkpoint_dir):
        metrics = extract_mae_from_checkpoints(checkpoint_dir)
        if metrics['fold_maes'] and all_metrics['fold_maes'] is None:
            all_metrics['fold_maes'] = metrics['fold_maes']
    
    return all_metrics

