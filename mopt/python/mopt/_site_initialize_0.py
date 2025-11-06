"""
Site initialization for mopt Python bindings.

This module is automatically imported when the mopt package is loaded,
and provides context initialization hooks for automatic dialect registration.
"""


def context_init_hook(context):
    """
    Context initialization hook for automatic dialect registration.
    This is called automatically when a new MLIR context is created.
    
    This hook registers:
    - All MLIR standard dialects (func, arith, tensor, etc.)
    - MRT dialect (mopt's custom dialect)
    - StableHLO dialects (required dependency)
    """
    # Import the register_mrt_dialect function from our C++ module
    from mopt._mlir_libs._mopt import register_mrt_dialect
    
    # Register MRT and standard MLIR dialects
    register_mrt_dialect(context)
    
    # Register StableHLO dialects (required)
    try:
        from mlir.dialects import stablehlo
    except ImportError as e:
        raise ImportError(
            "Failed to import stablehlo dialect. "
            "StableHLO is a required dependency for mopt. "
            "Please ensure StableHLO Python bindings are installed and available. "
            f"Original error: {e}"
        ) from e
    
    stablehlo.register_dialect(context, load=True)
    
    # Register CHLO dialect (required)
    try:
        from mlir.dialects import chlo
    except ImportError as e:
        raise ImportError(
            "Failed to import chlo dialect. "
            "CHLO is a required dependency for mopt. "
            "Please ensure StableHLO Python bindings (including CHLO) are installed and available. "
            f"Original error: {e}"
        ) from e
    
    chlo.register_dialect(context, load=True)


