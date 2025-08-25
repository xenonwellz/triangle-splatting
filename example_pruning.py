#!/usr/bin/env python3
"""
Example script demonstrating how to use triangle pruning in Triangle Splatting

This script shows different pruning configurations and how to run training with pruning enabled.
"""

import subprocess
import os

def run_training_with_pruning(scene_path, model_path, pruning_config):
    """
    Run training with specified pruning configuration
    
    Args:
        scene_path: Path to the input scene
        model_path: Output model path
        pruning_config: Dictionary with pruning parameters
    """
    
    # Base command
    cmd = [
        "python", "train.py",
        "-s", scene_path,
        "-m", model_path,
    ]
    
    # Add pruning arguments if enabled
    if pruning_config.get('enable_pruning', False):
        cmd.extend([
            "--enable_pruning",
            "--prune_interval", str(pruning_config.get('prune_interval', 1000)),
            "--prune_warmup", str(pruning_config.get('prune_warmup', 2000)),
            "--prune_max_iter", str(pruning_config.get('prune_max_iter', 25000)),
            "--prune_keep_ratio", str(pruning_config.get('prune_keep_ratio', 0.9)),
            "--prune_min_triangles", str(pruning_config.get('prune_min_triangles', 1000)),
            "--prune_score_type", pruning_config.get('prune_score_type', 'combined'),
        ])
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("Training completed successfully!")
    else:
        print(f"Training failed with error:\n{result.stderr}")
    
    return result.returncode == 0


def main():
    """
    Example usage of triangle pruning with different configurations
    """
    
    # Example scene path (modify as needed)
    scene_path = "/path/to/your/scene"
    base_output_path = "./output"
    
    # Configuration 1: Conservative pruning (keep 95% of triangles)
    conservative_pruning = {
        'enable_pruning': True,
        'prune_interval': 1500,        # Prune every 1500 iterations
        'prune_warmup': 3000,          # Start pruning after 3000 iterations
        'prune_max_iter': 25000,       # Stop pruning at 25000 iterations
        'prune_keep_ratio': 0.95,      # Keep 95% of triangles
        'prune_min_triangles': 1500,   # Never go below 1500 triangles
        'score_type': 'combined'       # Use combined scoring
    }
    
    # Configuration 2: Aggressive pruning (keep 85% of triangles)
    aggressive_pruning = {
        'enable_pruning': True,
        'prune_interval': 800,         # Prune every 800 iterations
        'prune_warmup': 2000,          # Start pruning after 2000 iterations
        'prune_max_iter': 20000,       # Stop pruning at 20000 iterations
        'prune_keep_ratio': 0.85,      # Keep 85% of triangles
        'prune_min_triangles': 800,    # Never go below 800 triangles
        'score_type': 'combined'       # Use combined scoring
    }
    
    # Configuration 3: Opacity-based pruning
    opacity_pruning = {
        'enable_pruning': True,
        'prune_interval': 1000,
        'prune_warmup': 2500,
        'prune_max_iter': 22000,
        'prune_keep_ratio': 0.90,
        'prune_min_triangles': 1000,
        'score_type': 'opacity'        # Only use opacity for scoring
    }
    
    # Configuration 4: No pruning (baseline)
    no_pruning = {
        'enable_pruning': False
    }
    
    configurations = [
        ("baseline_no_pruning", no_pruning),
        ("conservative_pruning", conservative_pruning),
        ("aggressive_pruning", aggressive_pruning),
        ("opacity_based_pruning", opacity_pruning),
    ]
    
    for config_name, config in configurations:
        print(f"\n{'='*60}")
        print(f"Running configuration: {config_name}")
        print(f"{'='*60}")
        
        output_path = os.path.join(base_output_path, config_name)
        
        success = run_training_with_pruning(scene_path, output_path, config)
        
        if success:
            print(f"✓ Configuration {config_name} completed successfully")
        else:
            print(f"✗ Configuration {config_name} failed")


if __name__ == "__main__":
    # NOTE: Update the scene_path below to point to your actual scene
    print("Triangle Splatting Pruning Example")
    print("="*40)
    print("Before running, please update the scene_path variable in main() function")
    print("to point to your actual scene data.")
    print()
    
    # Uncomment the line below and update scene path to run
    # main()
    
    print("Example command-line usage:")
    print()
    print("# Basic training with pruning:")
    print("python train.py -s /path/to/scene -m ./output/pruned_model --enable_pruning")
    print()
    print("# Custom pruning configuration:")
    print("python train.py -s /path/to/scene -m ./output/custom_pruned \\")
    print("    --enable_pruning \\")
    print("    --prune_interval 800 \\")
    print("    --prune_warmup 2000 \\")
    print("    --prune_keep_ratio 0.85 \\")
    print("    --prune_score_type combined")
    print()
    print("# Opacity-only pruning:")
    print("python train.py -s /path/to/scene -m ./output/opacity_pruned \\")
    print("    --enable_pruning \\")
    print("    --prune_score_type opacity")
