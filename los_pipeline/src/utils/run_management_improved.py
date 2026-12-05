"""
Improved Run Management with Better Directory Structure

Enhancements:
- Organized plot subdirectories for easier navigation
- Better structure for different types of outputs
- Support for multiple experiment runs
- Enhanced logging and tracking
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from zoneinfo import ZoneInfo
import logging

logger = logging.getLogger(__name__)


# Main directories
MAIN_SUBDIRS = [
    "artifacts",
    "logs",
    "plots",
    "reports",
    "counterfactuals",
]

# Plot subdirectories for better organization
PLOT_SUBDIRS = [
    "training",           # Training curves, loss plots
    "evaluation",         # Parity plots, residuals, calibration
    "imputation",         # Imputation quality, embeddings
    "explainability",     # SHAP plots, feature importance
    "moe",               # MoE routing, expert usage
    "counterfactual",     # Counterfactual analysis plots
]


@dataclass(frozen=True)
class ImprovedRunPaths:
    """
    Enhanced run paths with organized plot subdirectories.

    Directory structure:
    run_YYYYMMDD_HHMMSS/
    ├── artifacts/          # Model checkpoints, scalers, configs
    ├── logs/               # Training logs
    ├── plots/             # All visualizations (organized by category)
    │   ├── training/      # Learning curves, loss progression
    │   ├── evaluation/    # Performance plots (parity, residuals)
    │   ├── imputation/    # Imputation quality visualizations
    │   ├── explainability/ # SHAP and feature importance
    │   ├── moe/           # MoE routing and expert analysis
    │   └── counterfactual/ # Counterfactual sensitivity plots
    ├── reports/           # Metrics, summaries, model cards
    └── counterfactuals/   # Counterfactual data files
    """
    root: Path
    artifacts: Path
    logs: Path
    plots: Path
    reports: Path
    counterfactuals: Path

    # Plot subdirectories
    plots_training: Path
    plots_evaluation: Path
    plots_imputation: Path
    plots_explainability: Path
    plots_moe: Path
    plots_counterfactual: Path

    def as_dict(self) -> Dict[str, Path]:
        """Return all paths as a dictionary."""
        return {
            "root": self.root,
            "artifacts": self.artifacts,
            "logs": self.logs,
            "plots": self.plots,
            "reports": self.reports,
            "counterfactuals": self.counterfactuals,
            "plots_training": self.plots_training,
            "plots_evaluation": self.plots_evaluation,
            "plots_imputation": self.plots_imputation,
            "plots_explainability": self.plots_explainability,
            "plots_moe": self.plots_moe,
            "plots_counterfactual": self.plots_counterfactual,
        }

    def get_plot_dir(self, category: str) -> Path:
        """
        Get plot directory for a specific category.

        Args:
            category: One of 'training', 'evaluation', 'imputation',
                     'explainability', 'moe', 'counterfactual'

        Returns:
            Path to the plot subdirectory

        Raises:
            ValueError: If category is not recognized
        """
        category_map = {
            "training": self.plots_training,
            "evaluation": self.plots_evaluation,
            "imputation": self.plots_imputation,
            "explainability": self.plots_explainability,
            "moe": self.plots_moe,
            "counterfactual": self.plots_counterfactual,
        }

        if category not in category_map:
            raise ValueError(
                f"Unknown plot category: {category}. "
                f"Choose from: {list(category_map.keys())}"
            )

        return category_map[category]


def create_improved_run_directory(
    out_dir: Path,
    experiment_name: Optional[str] = None,
) -> ImprovedRunPaths:
    """
    Create a well-organized run directory with subdirectories.

    Args:
        out_dir: Base output directory
        experiment_name: Optional experiment name to include in directory name

    Returns:
        ImprovedRunPaths with all directory paths

    Directory naming:
        - Without experiment_name: run_YYYYMMDD_HHMMSS
        - With experiment_name: run_YYYYMMDD_HHMMSS_experimentname
    """
    # Create timestamp
    timestamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y%m%d_%H%M%S")

    # Create root directory name
    if experiment_name:
        # Sanitize experiment name
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in experiment_name)
        root_name = f"run_{timestamp}_{safe_name}"
    else:
        root_name = f"run_{timestamp}"

    root = out_dir / root_name
    root.mkdir(parents=True, exist_ok=False)

    logger.info(f"Created run directory: {root}")

    # Create main subdirectories
    sub_paths = {}
    for name in MAIN_SUBDIRS:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        sub_paths[name] = path
        logger.debug(f"  Created {name}/ subdirectory")

    # Create plot subdirectories for better organization
    plot_sub_paths = {}
    plots_root = sub_paths["plots"]
    for plot_category in PLOT_SUBDIRS:
        path = plots_root / plot_category
        path.mkdir(parents=True, exist_ok=True)
        plot_sub_paths[f"plots_{plot_category}"] = path
        logger.debug(f"  Created plots/{plot_category}/ subdirectory")

    # Create README in plots directory
    _create_plots_readme(plots_root)

    return ImprovedRunPaths(
        root=root,
        artifacts=sub_paths["artifacts"],
        logs=sub_paths["logs"],
        plots=sub_paths["plots"],
        reports=sub_paths["reports"],
        counterfactuals=sub_paths["counterfactuals"],
        plots_training=plot_sub_paths["plots_training"],
        plots_evaluation=plot_sub_paths["plots_evaluation"],
        plots_imputation=plot_sub_paths["plots_imputation"],
        plots_explainability=plot_sub_paths["plots_explainability"],
        plots_moe=plot_sub_paths["plots_moe"],
        plots_counterfactual=plot_sub_paths["plots_counterfactual"],
    )


def _create_plots_readme(plots_dir: Path) -> None:
    """Create a README file in the plots directory explaining the structure."""
    readme_path = plots_dir / "README.md"

    content = """# Plots Directory Structure

This directory contains all visualizations organized by category for easy navigation.

## Directory Organization

### 📈 training/
Training-related visualizations:
- `learning_curves.png` - Training and validation loss over epochs
- `loss_components.png` - Breakdown of different loss components
- `lr_schedule.png` - Learning rate schedule progression

### 📊 evaluation/
Model evaluation and performance plots:
- `parity.png` - Predicted vs actual values scatter plot
- `residuals.png` - Residual distribution histogram
- `calibration.png` - Quantile calibration curve (if quantile regression enabled)
- `error_distribution.png` - Error distribution by prediction range

### 🔄 imputation/
Imputation quality visualizations:
- `imputed_tsne_missingness.png` - t-SNE colored by missingness ratio
- `imputed_pca_missingness.png` - PCA colored by missingness ratio
- `imputed_umap_missingness.png` - UMAP colored by missingness ratio (if available)
- `imputed_tsne_uncertainty.png` - t-SNE colored by imputation uncertainty
- `missingness_heatmap.png` - Heatmap of missing values patterns

### 🔍 explainability/
SHAP and feature importance plots:
- `shap_bar.png` - Top features by mean absolute SHAP value
- `shap_beeswarm.png` - Beeswarm plot showing SHAP value distribution
- `shap_time_heatmap.png` - SHAP values over time heatmap
- `shap_time_heatmap_strict.png` - Strict time-based SHAP heatmap
- `shap_feature_bar_aggregated.png` - Feature importance aggregated over time
- `shap_time_bubble_grid.png` - Bubble grid visualization
- `shap_force_*.png` - Force plots for individual predictions

### 🎯 moe/
Mixture of Experts analysis:
- `expert_usage.png` - Bar chart of expert utilization
- `expert_time_heatmap.png` - Expert activation over time
- `expert_routing_flow.png` - Routing flow diagram (if available)

### 🔬 counterfactual/
Counterfactual analysis plots:
- `cfx_<feature>_t<time>.png` - Sensitivity plot for each feature-time pair
- Shows how predictions change when perturbing specific features

## File Naming Conventions

- All plots use descriptive names indicating content
- Counterfactual plots include feature name and timepoint
- SHAP force plots include sample index
- Timestamps are in the parent directory name

## Usage Tips

1. Start with `evaluation/` to check model performance
2. Check `training/` to diagnose training issues
3. Use `explainability/` to understand feature importance
4. Explore `moe/` to analyze expert behavior
5. Review `imputation/` to validate data quality
6. Investigate `counterfactual/` for what-if scenarios
"""

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.debug(f"Created plots README at {readme_path}")


# Backward compatibility: keep old interface but log deprecation warning
def create_run_directory(out_dir: Path) -> ImprovedRunPaths:
    """
    Legacy function for backward compatibility.

    DEPRECATED: Use create_improved_run_directory instead.
    """
    logger.warning(
        "create_run_directory is deprecated. "
        "Use create_improved_run_directory for better organization."
    )
    return create_improved_run_directory(out_dir)


# Helper function to organize existing plots
def organize_existing_plots(run_dir: Path) -> None:
    """
    Organize plots in an existing run directory into subdirectories.

    This function can be used to reorganize plots from old runs.

    Args:
        run_dir: Path to existing run directory
    """
    plots_dir = run_dir / "plots"
    if not plots_dir.exists():
        logger.warning(f"Plots directory not found: {plots_dir}")
        return

    logger.info(f"Organizing plots in {plots_dir}")

    # Create subdirectories if they don't exist
    for subdir in PLOT_SUBDIRS:
        (plots_dir / subdir).mkdir(exist_ok=True)

    # Define file patterns for each category
    patterns = {
        "training": ["learning_curves", "loss", "lr_"],
        "evaluation": ["parity", "residual", "calibration", "error"],
        "imputation": ["imputed_", "tsne", "pca", "umap", "missingness"],
        "explainability": ["shap_", "feature_importance"],
        "moe": ["expert_", "routing"],
        "counterfactual": ["cfx_"],
    }

    # Move files to appropriate subdirectories
    for file_path in plots_dir.glob("*.png"):
        if file_path.is_file():
            moved = False
            for category, keywords in patterns.items():
                if any(keyword in file_path.name.lower() for keyword in keywords):
                    dest = plots_dir / category / file_path.name
                    file_path.rename(dest)
                    logger.debug(f"Moved {file_path.name} to {category}/")
                    moved = True
                    break

            if not moved:
                logger.debug(f"Kept {file_path.name} in root plots directory")

    logger.info("Plot organization completed")
