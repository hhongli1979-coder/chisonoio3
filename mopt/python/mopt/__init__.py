"""
mopt - MLIR Optimization Tools

This package provides MLIR-based optimization tools and dialect support.
"""

# Version info
__version__ = '0.1.0'

# Import functions from the C++ extension module
# Note: _mopt extension is in _mlir_libs subdirectory
try:
    # Import CAPI registration function
    from mopt._mlir_libs._mopt import register_mrt_dialect
    
    __all__ = [
        'register_mrt_dialect',
        'get_llvm_lib_dir',  # Will be defined by setup.py
        '_mopt_enable_vendored_packages',  # Will be defined by setup.py
    ]
except ImportError as e:
    # Extension module import failed - this is a critical error
    import sys
    import os
    
    # 构建详细的错误信息
    error_msg = f"Failed to import _mopt extension module: {e}\n\n"
    error_msg += "Possible causes:\n"
    error_msg += "1. mopt was not built correctly (missing _mopt.*.so file)\n"
    error_msg += "2. Missing shared library dependencies (check with ldd)\n"
    error_msg += "3. Python version mismatch\n\n"
    
    # 检查 _mlir_libs 目录
    mopt_dir = os.path.dirname(__file__)
    mlir_libs_dir = os.path.join(mopt_dir, '_mlir_libs')
    if os.path.isdir(mlir_libs_dir):
        so_files = [f for f in os.listdir(mlir_libs_dir) if f.endswith('.so')]
        if so_files:
            error_msg += f"Found .so files in {mlir_libs_dir}:\n"
            for f in so_files:
                error_msg += f"  - {f}\n"
        else:
            error_msg += f"No .so files found in {mlir_libs_dir}\n"
    else:
        error_msg += f"_mlir_libs directory not found: {mlir_libs_dir}\n"
    
    error_msg += f"\nOriginal error: {e}"
    
    # 抛出异常，不要隐藏
    raise ImportError(error_msg) from e

# Note: setup.py will append vendoring code below this line, including:
# - _mopt_enable_vendored_packages() - Setup vendored packages (NOT auto-called)
# - get_llvm_lib_dir() - Get LLVM lib directory
