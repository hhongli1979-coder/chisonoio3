# AnnotateLinalgForHacc Pass Tests

This directory contains tests for the `annotate-linalg-for-hacc` pass.

**Note**: This pass is now part of the `StablehloToLinalg` conversion library
(`mopt/lib/Conversion/StablehloToLinalg/AnnotateForHaccPass.cc`), as it's a
post-processing step for Linalg conversion.

## Test Files

1. **`annotate_linalg_test.mlir`** - MLIR lit tests
   - Tests various scenarios: with/without Linalg ops, idempotency, etc.
   - Run with: `mopt-opt --annotate-linalg-for-hacc annotate_linalg_test.mlir | FileCheck annotate_linalg_test.mlir`

2. **`test_annotate_linalg.py`** - Python integration tests
   - Tests the pass through Python API
   - Tests full pipeline: StableHLO -> Linalg -> hacc annotation
   - Run with: `python test_annotate_linalg.py`

## Running Tests

### Build the project first

```bash
cd /home/lmy/inferrt/vllm-mindspore
./build.sh
```

### Run MLIR tests

```bash
cd /home/lmy/inferrt/vllm-mindspore/mopt/build
# Run all MLIR tests
ninja check-mopt

# Or run specific test
./bin/mopt-opt --annotate-linalg-for-hacc ../tests/st/mopt/annotate_linalg_test.mlir
```

### Run Python tests

```bash
cd /home/lmy/inferrt/vllm-mindspore/tests/st/mopt
python test_annotate_linalg.py
```

## Test Coverage

- [PASS] Functions with Linalg operations are annotated
- [PASS] Functions without Linalg operations are NOT annotated
- [PASS] Already annotated functions remain unchanged (idempotency)
- [PASS] Various Linalg operations: fill, generic, matmul
- [PASS] Full pipeline: StableHLO -> Linalg -> hacc annotation

## Expected Output

After running the pass, functions with Linalg operations should have:
```mlir
func.func @kernel(...) attributes {
    hacc.entry,
    hacc.function_kind = "#hacc.function_kind<HOST>"
} {
    // Linalg operations...
}
```

## Troubleshooting

If tests fail with "unknown pass 'annotate-linalg-for-hacc'":
1. Ensure the project is built: `./build.sh`
2. Check that CMakeLists.txt includes the new pass
3. Verify pass registration in Passes.td

If Python tests fail to import mopt:
1. Ensure mopt Python bindings are built
2. Check PYTHONPATH includes mopt/python directory

