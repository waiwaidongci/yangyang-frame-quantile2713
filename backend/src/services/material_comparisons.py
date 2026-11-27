from .material_workflow import (
    comparison_info,
    create_comparison,
    get_comparison,
    list_comparisons,
    recompute_comparison,
)

compare = create_comparison
create_material_comparison = create_comparison
create_model_comparison = create_comparison
recompute = recompute_comparison
refresh_comparison = recompute_comparison

__all__ = [
    "comparison_info", "create_comparison", "compare",
    "create_material_comparison", "create_model_comparison",
    "get_comparison", "list_comparisons", "recompute_comparison",
    "recompute", "refresh_comparison",
]
