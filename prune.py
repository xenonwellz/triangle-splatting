import torch
import torch.nn.functional as F
from utils.image_utils import psnr
from utils.loss_utils import ssim


def compute_triangle_visibility(triangle_model, render_pkg):
    """
    Compute triangle visibility score based on rendering contribution
    """
    with torch.no_grad():
        # Get importance/contribution scores from rendering
        importance_score = render_pkg.get("max_blending", triangle_model.importance_score)
        # Normalize to [0,1] range
        if importance_score.max() > importance_score.min():
            visibility = (importance_score - importance_score.min()) / (importance_score.max() - importance_score.min())
        else:
            visibility = torch.ones_like(importance_score)
        return visibility.squeeze()


def compute_photometric_residual(rendered_image, gt_image):
    """
    Compute per-pixel photometric residual
    Returns mean residual as scalar
    """
    with torch.no_grad():
        # L1 residual
        residual = torch.abs(rendered_image - gt_image).mean()
        return residual


def compute_triangle_scores(triangle_model, render_pkg, gt_image, score_type="combined"):
    """
    Compute pruning scores for triangles based on different criteria
    
    Args:
        triangle_model: TriangleModel instance
        render_pkg: Rendering output package
        gt_image: Ground truth image
        score_type: "opacity", "visibility", "residual", or "combined"
    
    Returns:
        scores: Tensor of shape (N,) with pruning scores (higher = more likely to prune)
    """
    with torch.no_grad():
        num_triangles = triangle_model.get_opacity.shape[0]
        
        if score_type == "opacity":
            # Low opacity triangles are candidates for pruning
            alpha = triangle_model.get_opacity.squeeze()
            scores = 1.0 - torch.sigmoid(alpha)  # Higher score = lower opacity
            
        elif score_type == "visibility":
            # Low visibility triangles are candidates for pruning
            visibility = compute_triangle_visibility(triangle_model, render_pkg)
            scores = 1.0 - visibility  # Higher score = lower visibility
            
        elif score_type == "residual":
            # High residual areas suggest ineffective triangles
            residual = compute_photometric_residual(render_pkg["render"], gt_image)
            # Use importance score as proxy for per-triangle contribution to residual
            importance = triangle_model.importance_score
            if importance.numel() == num_triangles:
                scores = residual * (1.0 - importance.squeeze())
            else:
                scores = torch.full((num_triangles,), residual.item(), device="cuda")
                
        elif score_type == "combined":
            # Combine opacity, visibility, and contribution
            alpha = torch.sigmoid(triangle_model.get_opacity.squeeze())
            visibility = compute_triangle_visibility(triangle_model, render_pkg)
            residual = compute_photometric_residual(render_pkg["render"], gt_image)
            
            # Weighted combination (higher score = more likely to prune)
            opacity_score = 1.0 - alpha  # Low opacity = high prune score
            visibility_score = 1.0 - visibility  # Low visibility = high prune score
            
            # Combine with weights
            scores = (0.4 * opacity_score + 
                     0.4 * visibility_score + 
                     0.2 * residual)
                     
        else:
            raise ValueError(f"Unknown score_type: {score_type}")
            
        return scores


def prune_triangles(triangle_model, scores, keep_ratio=0.9, min_triangles=1000):
    """
    Prune triangles based on scores, keeping only the best ones
    
    Args:
        triangle_model: TriangleModel instance
        scores: Pruning scores (higher = more likely to prune)
        keep_ratio: Fraction of triangles to keep (0.9 = keep 90%)
        min_triangles: Minimum number of triangles to maintain
        
    Returns:
        pruned_mask: Boolean mask indicating which triangles were pruned
    """
    with torch.no_grad():
        num_triangles = scores.shape[0]
        
        # Don't prune if we have too few triangles
        if num_triangles <= min_triangles:
            return torch.zeros(num_triangles, dtype=torch.bool, device=scores.device)
        
        # Calculate how many to keep
        num_keep = max(int(num_triangles * keep_ratio), min_triangles)
        
        # Find cutoff threshold (keep triangles with lowest scores)
        if num_keep >= num_triangles:
            # Keep all triangles
            prune_mask = torch.zeros(num_triangles, dtype=torch.bool, device=scores.device)
        else:
            # Sort scores and find cutoff
            sorted_scores, sorted_indices = torch.sort(scores)
            cutoff_score = sorted_scores[num_keep - 1]
            
            # Create pruning mask (True = prune, False = keep)
            prune_mask = scores > cutoff_score
            
            # If we have ties at the cutoff, randomly break them
            tied_mask = scores == cutoff_score
            if tied_mask.sum() > 0:
                num_tied = tied_mask.sum().item()
                num_tied_to_keep = num_keep - (scores < cutoff_score).sum().item()
                if num_tied_to_keep > 0:
                    tied_indices = torch.where(tied_mask)[0]
                    keep_tied = tied_indices[torch.randperm(num_tied)[:num_tied_to_keep]]
                    prune_mask[keep_tied] = False
        
        # Apply pruning using existing prune_points method
        if prune_mask.sum() > 0:
            print(f"Pruning {prune_mask.sum().item()} triangles (keeping {(~prune_mask).sum().item()})")
            triangle_model.prune_points(prune_mask)
        
        return prune_mask


def should_prune(iteration, prune_interval=1000, warmup_steps=2000, max_iterations=30000):
    """
    Determine if pruning should be performed at this iteration
    
    Args:
        iteration: Current training iteration
        prune_interval: How often to prune (every N steps)
        warmup_steps: Don't prune before this many steps
        max_iterations: Stop pruning after this many steps
        
    Returns:
        bool: Whether to perform pruning
    """
    return (iteration >= warmup_steps and 
            iteration <= max_iterations and 
            iteration % prune_interval == 0)


def prune_step(triangle_model, render_pkg, gt_image, iteration, 
               prune_config=None):
    """
    Complete pruning step with configurable parameters
    
    Args:
        triangle_model: TriangleModel instance
        render_pkg: Current rendering output
        gt_image: Ground truth image
        iteration: Current training iteration
        prune_config: Dictionary with pruning configuration
        
    Returns:
        bool: Whether pruning was performed
    """
    if prune_config is None:
        prune_config = {
            'prune_interval': 1000,
            'warmup_steps': 2000,
            'max_iterations': 25000,
            'keep_ratio': 0.9,
            'min_triangles': 1000,
            'score_type': 'combined'
        }
    
    if not should_prune(iteration, 
                       prune_config['prune_interval'],
                       prune_config['warmup_steps'], 
                       prune_config['max_iterations']):
        return False
    
    # Compute pruning scores
    scores = compute_triangle_scores(triangle_model, render_pkg, gt_image, 
                                   prune_config['score_type'])
    
    # Perform pruning
    prune_triangles(triangle_model, scores, 
                   prune_config['keep_ratio'],
                   prune_config['min_triangles'])
    
    return True
