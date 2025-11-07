"""
MLIR context initialization for mopt package.

This module is automatically imported when the mopt._mlir_libs package is loaded.
It provides a context_init_hook function that is called whenever a new MLIR
context is created, ensuring all necessary dialects are registered.
"""

def context_init_hook(context):
    """
    Initialize MLIR context with all required dialects.
    
    This function is called automatically by the MLIR Python bindings
    when creating a new context.
    
    Args:
        context: MlirContext object to initialize
    """
    from ._mopt import register_mrt_dialect, register_all_dialects
    from ._stablehlo import register_dialect as register_stablehlo_dialect

    register_stablehlo_dialect(context)
    
    # Register MRT dialect (our custom dialect)
    register_mrt_dialect(context)
    
    # Allow unregistered dialects for flexibility during development
    context.allow_unregistered_dialects = True

