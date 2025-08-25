# Triangle Pruning for Triangle Splatting

This branch adds intelligent triangle pruning capabilities to the Triangle Splatting training process, allowing you to automatically remove low-quality or unnecessary triangles during training to improve efficiency and reduce noise.

## Features

- **Multiple Scoring Methods**: Prune triangles based on opacity, visibility, photometric residual, or a combination
- **Configurable Pruning**: Control when, how often, and how aggressively to prune
- **Safe Pruning**: Maintains minimum triangle counts and uses warmup periods
- **Integration with Existing Training**: Seamlessly works with the existing densification process

## Quick Start

### Basic Usage

Enable pruning during training by adding the `--enable_pruning` flag:

```bash
python train.py -s /path/to/scene -m ./output/pruned_model --enable_pruning
```

### Custom Configuration

```bash
python train.py -s /path/to/scene -m ./output/custom_pruned \
    --enable_pruning \
    --prune_interval 800 \
    --prune_warmup 2000 \
    --prune_keep_ratio 0.85 \
    --prune_score_type combined
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--enable_pruning` | False | Enable triangle pruning during training |
| `--prune_interval` | 1000 | How often to prune (every N iterations) |
| `--prune_warmup` | 2000 | Iterations before starting pruning |
| `--prune_max_iter` | 25000 | Stop pruning after this iteration |
| `--prune_keep_ratio` | 0.9 | Fraction of triangles to keep (0.9 = keep 90%) |
| `--prune_min_triangles` | 1000 | Minimum number of triangles to maintain |
| `--prune_score_type` | combined | Scoring method: `opacity`, `visibility`, `residual`, or `combined` |

## Scoring Methods

### 1. Opacity-based (`--prune_score_type opacity`)
- Removes triangles with low opacity values
- Good for removing transparent/invisible triangles
- Fast and simple

### 2. Visibility-based (`--prune_score_type visibility`) 
- Removes triangles that contribute little to the final rendering
- Based on the max_blending values from the rasterizer
- Effective for removing triangles in occluded areas

### 3. Residual-based (`--prune_score_type residual`)
- Removes triangles in areas with high photometric error
- Targets triangles that aren't helping reduce reconstruction loss
- Good for removing noisy triangles

### 4. Combined (`--prune_score_type combined`) - **Recommended**
- Combines opacity (40%), visibility (40%), and residual (20%) scores
- Provides balanced pruning that considers multiple factors
- Generally produces the best results

## Recommended Configurations

### Conservative Pruning (High Quality)
```bash
--enable_pruning \
--prune_interval 1500 \
--prune_warmup 3000 \
--prune_keep_ratio 0.95 \
--prune_min_triangles 1500 \
--prune_score_type combined
```

### Aggressive Pruning (High Efficiency)
```bash
--enable_pruning \
--prune_interval 800 \
--prune_warmup 2000 \
--prune_keep_ratio 0.85 \
--prune_min_triangles 800 \
--prune_score_type combined
```

### Noise Reduction Focus
```bash
--enable_pruning \
--prune_interval 1000 \
--prune_warmup 2500 \
--prune_keep_ratio 0.90 \
--prune_min_triangles 1000 \
--prune_score_type opacity
```

## How It Works

1. **Warmup Period**: Training proceeds normally without pruning for the first `prune_warmup` iterations
2. **Scoring**: Every `prune_interval` iterations, triangles are scored based on the selected method
3. **Selection**: Triangles with the highest scores (worst performing) are selected for removal
4. **Pruning**: The worst `(1 - keep_ratio) * 100%` of triangles are removed, respecting the minimum count
5. **Recovery**: Training continues, allowing remaining triangles to adapt and new triangles to be added through densification

## Integration with Existing Systems

The pruning system works alongside the existing densification process:
- **Densification** adds new triangles in under-represented areas
- **Pruning** removes low-quality triangles
- **Together** they maintain an optimal triangle distribution

## Performance Considerations

- **Memory**: Pruning reduces GPU memory usage by removing unnecessary triangles
- **Speed**: Fewer triangles means faster rendering during training
- **Quality**: Proper pruning can improve final quality by removing noise
- **Overhead**: Pruning computation is minimal compared to rendering and backpropagation

## Troubleshooting

### Training Becomes Unstable
- Increase `prune_warmup` to allow more stabilization time
- Decrease `prune_keep_ratio` to prune less aggressively
- Increase `prune_interval` to prune less frequently

### Poor Final Quality
- Increase `prune_keep_ratio` to keep more triangles
- Switch to `combined` or `opacity` scoring
- Increase `prune_min_triangles` to maintain more geometry

### Not Enough Pruning Effect
- Decrease `prune_keep_ratio` to prune more aggressively
- Decrease `prune_interval` to prune more frequently
- Try `visibility` or `residual` scoring for different triangle selection

## Example Script

See `example_pruning.py` for a complete example showing how to run training with different pruning configurations and compare results.

## Technical Details

The pruning system leverages the existing `prune_points` method in `TriangleModel` but adds intelligent scoring to determine which triangles to remove. All triangle-related buffers are properly synchronized:

- Triangle vertex positions (`_triangles_points`)
- Color features (`_features_dc`, `_features_rest`) 
- Opacity values (`_opacity`)
- Sigma values (`_sigma`)
- Mask values (`_mask`)
- Metadata (counts, cumulative sums, etc.)

The implementation ensures that triangle indices remain consistent and the optimizer state is properly updated after pruning operations.
