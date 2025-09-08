#!/bin/bash
set -e


##################################################
# Process build options
##################################################
usage()
{
  echo "Usage:"
  echo "bash build.sh [-D] [-d [lexer,parser,compiler,vm,tensor,ops,pass,runtime,py]] [-i] [-h]"
  echo ""
  echo "Options:"
  echo "    -d Enable log print of modules, separated by comma(eg. -d parser,compiler),"
  echo "       default off"
  echo "    -h Print usage"
  echo "    -i Enable increment building, default off"
  echo "    -D Debug version, default release version"
  echo "    -a Enable pytorch aten kernel, default off"
  echo "    -o Enable optimizer, default off"
}

process_options()
{
    while getopts 'Dd:hia' OPT; do
        case $OPT in
            D)
                # Debug version or not.
                # -D
                export DEBUG="-DDEBUG=on";;
            d)
                # Enable log out for modules.
                # -d lexer,parser,compiler,vm,ir,rt,dapy
                OPTARGS=(${OPTARG//,/ })
                for ARG in ${OPTARGS[@]}
                do
                    export DEBUG_LOG_OUT="$DEBUG_LOG_OUT -DDEBUG_LOG_OUT_$ARG=on"
                done
                ;;
            i) export INC_BUILD=1;;
            a)
                export ENABLE_KERNEL_ATEN="-DENABLE_KERNEL_ATEN=on"
                export TEST_TORCH=1
                ;;
            o) export BUILD_OPT=1;;
            h)
                usage
                exit 0
                ;;
            ?)
                usage
                exit 1
                ;;
        esac
    done
}

process_options $@
INFERRT_CMAKE_ARGS="${INFERRT_CMAKE_ARGS} $DEBUG $DEBUG_LOG_OUT $ENABLE_KERNEL_ATEN"
DAPY_CMAKE_ARGS="${DAPY_CMAKE_ARGS} $DEBUG $DEBUG_LOG_OUT $ENABLE_KERNEL_ATEN"


##################################################
# Prepare source and build directories
##################################################
CURRENT_PATH=$(pwd)
SCRIPT_PATH=$(dirname "$0")

INFERRT_PATH=$CURRENT_PATH
BUILD_DIR=$CURRENT_PATH/build

# Make sure the build directory exists
make_sure_build_dir()
{
    if [ -d "$1" ]; then
        echo "$1 already exists."
    else
        mkdir -p $1
    fi

    if [ ! -d "$1" ]; then
        echo "error: $1 NOT exists."
        return
    fi
}
make_sure_build_dir $BUILD_DIR

# Try using ccache
if type -P ccache &>/dev/null; then
    echo "ccache found, using ccache for building."
    export CCACHE_CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
else
    echo "ccache not found, using default compiler."
    export CCACHE_CMAKE_ARGS=""
fi

# Update submodules
git submodule update --init --progress --depth 1

##################################################
# Build llvm-project (with mlir) as external library
##################################################
LLVM_SRC_DIR=$INFERRT_PATH/third_party/llvm-project/llvm
LLVM_BUILD_DIR=$BUILD_DIR/third_party/llvm-project/build
LLVM_INSTALL_DIR=$BUILD_DIR/third_party/llvm-project/install

make_sure_build_dir $LLVM_BUILD_DIR
make_sure_build_dir $LLVM_INSTALL_DIR

cd $LLVM_BUILD_DIR

if [[ $INC_BUILD != 1 ]]; then
    echo "Configuring and building llvm+mlir..."
    cmake -G Ninja $LLVM_SRC_DIR \
        -DLLVM_ENABLE_PROJECTS="mlir" \
        -DLLVM_TARGETS_TO_BUILD="host" \
        -DCMAKE_BUILD_TYPE=Release \
        -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
        -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_INCLUDE_TESTS=OFF \
        -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_BUILD_TOOLS=OFF \
        -DLLVM_BUILD_UTILS=OFF \
        -DMLIR_INCLUDE_TESTS=OFF \
        -DMLIR_INCLUDE_EXAMPLES=OFF \
        -DCMAKE_INSTALL_PREFIX=$LLVM_INSTALL_DIR \
        $CCACHE_CMAKE_ARGS
    ninja install
fi

cd $CURRENT_PATH

##################################################
# Make da & dapy execution and shared library
##################################################
cd $BUILD_DIR
if [[ $INC_BUILD != 1 ]]; then
    cmake $INFERRT_PATH $CCACHE_CMAKE_ARGS $INFERRT_CMAKE_ARGS $DAPY_CMAKE_ARGS \
        -DLLVM_DIR=$LLVM_INSTALL_DIR/lib/cmake/llvm \
        -DMLIR_DIR=$LLVM_INSTALL_DIR/lib/cmake/mlir
fi
make


##################################################
# Run essential test
##################################################
# Run inferrt test
export DART_KERNEL_LIB_PATH=$BUILD_DIR/inferrt/src/ops/dummy/libkernel_dummy.so
export DART_KERNEL_LIB_NAME=Dummy
echo "=============================="
echo "Run da execution test cases:"
echo "# 1/2: ./da sample/fibonacci_20.da"
$BUILD_DIR/inferrt/src/da $INFERRT_PATH/inferrt/src/lang/sample/fibonacci_20.da
echo "# 2/2: ./da sample/da_llm_sample.da"
$BUILD_DIR/inferrt/src/da $INFERRT_PATH/inferrt/src/lang/sample/da_llm_sample.da
echo "=============================="

# Run python test
echo "=============================="
echo "Run python test case:"
echo "python check_api.py"
echo "=============================="
export PYTHONPATH=$BUILD_DIR/inferrt/src/pybind/mrt:$INFERRT_PATH/inferrt/python
echo "PYTHONPATH=$PYTHONPATH"
python $INFERRT_PATH/inferrt/python/check_api.py

# Run pytorch backend test
if [[ $TEST_TORCH == 1 ]]; then
    echo "=============================="
    echo "Run pytorch backend test case:"
    echo "python check_backend.py"
    echo "=============================="
    export PYTHONPATH=$BUILD_DIR/inferrt/src/pybind/mrt:$BUILD_DIR/inferrt/src/pybind/mrt_torch:$INFERRT_PATH/inferrt/python
    export DART_KERNEL_LIB_PATH=$BUILD_DIR/inferrt/src/ops/cpu/aten/libkernel_aten.so
    export DART_KERNEL_LIB_NAME=Aten
    python $INFERRT_PATH/inferrt/python/check_backend.py
fi
