#!/bin/bash
# quick_e2e_test.sh - Run end-to-end tests quickly

set -e

echo "Starting end-to-end tests..."
echo ""

# Set environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "Project root: $PROJECT_ROOT"
echo ""

# Run tests
echo "============================================================"
echo "Running basic add test..."
echo "============================================================"
python "$SCRIPT_DIR/test_e2e_basic_add.py"
echo ""

echo "============================================================"
echo "Running dynamic shape test..."
echo "============================================================"
python "$SCRIPT_DIR/test_e2e_dynamic_shape.py"
echo ""

echo "============================================================"
echo "Running reduce operations test..."
echo "============================================================"
python "$SCRIPT_DIR/test_e2e_reduce_sum.py"
echo ""

echo "============================================================"
echo "Running PyTorch integration test..."
echo "============================================================"
python "$SCRIPT_DIR/test_e2e_pytorch_integration.py"
echo ""

echo "============================================================"
echo "Running OpLinalgCall test..."
echo "============================================================"
python "$SCRIPT_DIR/ops/test_op_linalg_call_e2e.py"
echo ""

echo "============================================================"
echo "All tests completed!"
echo "============================================================"
