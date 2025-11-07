"""
mopt - MLIR Optimization Tools

This package provides MLIR-based optimization tools and dialect support.
"""

# Version info
__version__ = '0.1.0'

from mopt._mlir_libs._mopt import *
from mopt._mlir_libs._mlir import ir

__all__ = [
    'get_llvm_lib_dir',  # Will be defined by setup.py
    '_mopt_enable_vendored_packages',  # Will be defined by setup.py
]

# Note: setup.py will append vendoring code below this line, including:
# - _mopt_enable_vendored_packages() - Setup vendored packages (NOT auto-called)
# - get_llvm_lib_dir() - Get LLVM lib directory
