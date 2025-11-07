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
    from ._mopt import register_mrt_dialect
    
    # Register MRT dialect (will also register standard dialects)
    register_mrt_dialect(context)
    
    # Allow unregistered dialects for flexibility during development
    context.allow_unregistered_dialects = True

