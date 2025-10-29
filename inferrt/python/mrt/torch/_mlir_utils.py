from typing import Any, Dict, List, Optional, Tuple as PyTuple

from ..ir import GraphExecutor, Node, Op
from .utils import from_torch, to_torch, update_tensor_data


def setup_torch_mlir_path():
    """设置 torch_mlir 的 Python 路径。
    
    通过 import mopt 并显式调用 _mopt_enable_vendored_packages()，
    将 torch_mlir 添加到 sys.path。这样后续就可以 import torch_mlir 了。
    
    注意：这个函数只设置路径，不加载任何动态库。
    """
    import sys
    
    # 如果已经设置过，直接返回
    if hasattr(sys, '_mopt_torch_mlir_path_setup'):
        return
    
    # Import mopt（不会自动调用 vendoring setup）
    import mopt  # 不捕获异常，让导入错误暴露出来
    
    # 显式调用 vendoring setup 函数（如果存在）
    if hasattr(mopt, '_mopt_enable_vendored_packages'):
        mopt._mopt_enable_vendored_packages()  # 不捕获异常
    else:
        raise RuntimeError("mopt._mopt_enable_vendored_packages 不存在，可能是构建问题")
    
    sys._mopt_torch_mlir_path_setup = True  # type: ignore[attr-defined]


def ensure_llvm_libs_loaded(force_load: bool = False):
    """懒加载 LLVM/MLIR 动态库（仅在首次使用 MLIR 功能时调用）。
    
    使用白名单机制，明确指定需要加载的库及其顺序。
    修改白名单时请注意：
    1. 基础依赖库应该放在前面
    2. 可以指定不带版本号的库名（如 libMLIR-C.so），会自动查找带版本号的实际文件
    3. 如果库不存在会自动跳过，不会报错
    
    Args:
        force_load: 是否强制加载。如果为 False 且 torch_mlir 已导入，则跳过加载
                    （避免与 torch_mlir 的 MLIR 库实例冲突）
    """
    import sys
    
    # 首先确保 torch_mlir 路径已设置（触发 mopt vendoring）
    setup_torch_mlir_path()
    
    if hasattr(sys, '_mopt_llvm_libs_loaded'):
        return  # Already loaded
    
    # 检测 torch_mlir 是否已加载
    # 如果 torch_mlir 已经加载，它自带的 MLIR 库已经在内存中
    # 再加载白名单中的库会创建第二个 MLIR 实例，导致方言注册表隔离
    if not force_load:
        if 'torch_mlir' in sys.modules:
            # torch_mlir 已加载，使用它的 MLIR 库，不再额外加载
            import os
            if os.environ.get('MRT_DEBUG_MLIR_LOAD'):
                print("[MRT] torch_mlir 已加载，跳过白名单库加载以避免 MLIR 实例冲突")
            sys._mopt_llvm_libs_loaded = True  # type: ignore[attr-defined]
            return
    
    try:
        # Import mopt to trigger vendoring setup and get lib dir
        import mopt  # noqa: F401
        llvm_lib_dir = mopt.get_llvm_lib_dir()  # type: ignore[attr-defined]
    except Exception:
        llvm_lib_dir = None
    
    if llvm_lib_dir is None:
        return  # No vendored LLVM libs
    
    try:
        import ctypes
        import glob
        import os
        
        # 白名单：按顺序指定需要加载的库
        # 格式：(库名前缀, RTLD模式)
        # 库名可以是不带版本号的，如 "libMLIR-C.so"，会自动匹配 "libMLIR-C.so.19.0git" 等
        req_lib_list = [
            # 1. LLVM 基础支持库（最先加载）
            ("libLLVMSupport.so", ctypes.RTLD_GLOBAL),
            ("libLLVMDemangle.so", ctypes.RTLD_GLOBAL),
            
            # 2. MLIR 核心支持库
            ("libMLIRSupport.so", ctypes.RTLD_GLOBAL),
            
            # 3. MLIR C API 主库（Python 绑定核心依赖）
            ("libMLIR-C.so", ctypes.RTLD_GLOBAL),
            
            # 4. MLIR Python C API 扩展（from mlir import ir 需要）
            ("libMLIRCAPIIR.so", ctypes.RTLD_GLOBAL),           # IR 核心
            ("libMLIRCAPIRegistration.so", ctypes.RTLD_GLOBAL),  # 方言注册
            
            # 5. 常用方言的 C API（根据实际使用的方言按需添加）
            ("libMLIRCAPIFunc.so", ctypes.RTLD_GLOBAL),         # func 方言
            ("libMLIRCAPIBuiltin.so", ctypes.RTLD_GLOBAL),      # builtin 方言
            
            # 6. Pass 管理相关（如果使用 PassManager）
            ("libMLIRCAPITransforms.so", ctypes.RTLD_GLOBAL),
            
            # 7. MLIR Runner 工具库（如果需要执行引擎）
            ("libmlir_c_runner_utils.so", ctypes.RTLD_GLOBAL),
            
            # 8. 其他必需的库可以在这里添加
            # StableHLO 相关（如果使用）
            # ("libMLIRCAPIStablehlo.so", ctypes.RTLD_GLOBAL),
            
            # 自定义方言（根据项目需要）
            # ("libMLIRCAAPIMrt.so", ctypes.RTLD_GLOBAL),
        ]
        
        def find_library_file(lib_dir: str, lib_prefix: str) -> Optional[str]:
            """查找库文件，支持版本号匹配。
            
            例如：lib_prefix="libMLIR-C.so" 
            可以匹配到 "libMLIR-C.so.19.0git" 或 "libMLIR-C.so"
            优先返回带版本号的实际文件，避免符号链接。
            """
            # 精确匹配
            exact_path = os.path.join(lib_dir, lib_prefix)
            if os.path.isfile(exact_path) and not os.path.islink(exact_path):
                return exact_path
            
            # 模糊匹配（查找带版本号的）
            pattern = os.path.join(lib_dir, lib_prefix + "*")
            candidates = glob.glob(pattern)
            
            # 过滤掉符号链接，只保留实际文件
            real_files = [f for f in candidates if not os.path.islink(f)]
            
            if real_files:
                # 优先选择带版本号的（文件名更长的通常是带版本号的）
                real_files.sort(key=lambda x: len(os.path.basename(x)), reverse=True)
                return real_files[0]
            
            # 如果没有实际文件，但有符号链接，也可以用
            if candidates:
                return candidates[0]
            
            return None
        
        # 按白名单顺序加载库
        loaded_libs = []
        debug_mode = os.environ.get('MRT_DEBUG_MLIR_LOAD')
        
        for lib_name, rtld_mode in req_lib_list:
            lib_path = find_library_file(llvm_lib_dir, lib_name)
            if lib_path is None:
                # 库不存在，跳过（这是正常的，可能某些库在特定构建中不存在）
                if debug_mode:
                    print(f"[MRT] 库不存在，跳过: {lib_name}")
                continue
            
            try:
                ctypes.CDLL(lib_path, mode=rtld_mode)
                loaded_libs.append(os.path.basename(lib_path))
                if debug_mode:
                    print(f"[MRT] 成功加载: {os.path.basename(lib_path)}")
            except Exception as e:
                # 加载失败（可能缺少依赖），静默跳过
                if debug_mode:
                    print(f"[MRT] 加载失败 {lib_path}: {e}")
                pass
        
        if debug_mode and loaded_libs:
            print(f"[MRT] 共加载 {len(loaded_libs)} 个白名单库")
        
        sys._mopt_llvm_libs_loaded = True  # type: ignore[attr-defined]
    except Exception:
        pass


def _register_dialects(context=None):
    """注册必要的 MLIR 方言（包括 stablehlo）。
    
    Args:
        context: MLIR Context 对象，如果为 None 则使用当前上下文
        
    策略：
    1. 如果 context 是 None，不做任何事（让 MLIR 库自己处理）
    2. 否则，只在我们自己创建的 Context 上注册方言
    3. 不要在 torch-mlir 创建的 Context 上注册，避免冲突
    
    Raises:
        ImportError: 如果 mopt 不可用
        RuntimeError: 如果方言注册失败
    """
    # 如果没有提供 context，不做任何事
    # torch-mlir 会自己处理方言注册
    if context is None:
        return
    
    # 检查是否应该注册 mopt 的方言
    # 只在明确需要时（即不是 torch-mlir 的 Context）才注册
    # 通过检查 context 是否已经有 torch dialect 来判断
    if hasattr(context, 'dialects'):
        try:
            _ = context.dialects.torch
            # 有 torch dialect，这是 torch-mlir 的 Context
            # 不要注册，直接返回
            return
        except AttributeError:
            # 没有 torch dialect，这是我们自己的 Context
            # 继续注册
            pass
    
    # 注册 mopt 的方言（不捕获异常，让错误暴露）
    import mopt  # type: ignore # noqa: F401
    
    # 注册方言（StableHLO 总是启用，如果失败会抛出异常）
    mopt.register_dialect(context)


def check_dialect_availability(dialect_name: str = "stablehlo") -> bool:
    """检查指定方言是否可用。
    
    Args:
        dialect_name: 方言名称，默认 "stablehlo"
        
    Returns:
        bool: 方言是否可用
        
    示例:
        >>> if not check_dialect_availability("stablehlo"):
        ...     print("stablehlo 方言不可用，请检查 torch_mlir 安装")
    """
    try:
        from mlir import ir  # type: ignore
        
        # 先确保方言已注册
        _register_dialects()
        
        with ir.Context() as ctx:
            _register_dialects(ctx)
            
            # 尝试创建一个使用该方言的简单 IR 来测试
            test_ir = f"""
            module {{
              func.func @test() {{
                return
              }}
            }}
            """
            try:
                ir.Module.parse(test_ir)
                # 如果能解析基础 IR，说明 MLIR 绑定工作正常
                
                # 检查方言是否在注册表中
                # 不同版本的 MLIR Python 绑定 API 可能不同
                if hasattr(ctx, 'dialects'):
                    # 新版本 API
                    try:
                        getattr(ctx.dialects, dialect_name)
                        return True
                    except AttributeError:
                        pass
                
                # 尝试解析包含该方言的 IR
                dialect_test_ir = f"""
                module {{
                  func.func @test(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {{
                    %0 = "{dialect_name}.custom_op"(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    return %0 : tensor<2x3xf32>
                  }}
                }}
                """
                try:
                    ir.Module.parse(dialect_test_ir)
                    return True
                except Exception:
                    return False
                    
            except Exception:
                return False
    except Exception:
        return False


def _elemtype_to_torch_dtype(elem_ty) -> "torch.dtype":  # type: ignore[name-defined]
    import torch  # type: ignore
    s = str(elem_ty)
    if s in ("f32", "tensor<f32>"):
        return torch.float32
    if s == "f16":
        return torch.float16
    if s == "bf16":
        return torch.bfloat16
    if s in ("i64", "si64"):
        return torch.int64
    if s in ("i32", "si32"):
        return torch.int32
    if s in ("i16", "si16"):
        return torch.int16
    if s in ("i8", "si8"):
        return torch.int8
    if s in ("ui8", "uint8"):
        return torch.uint8
    raise NotImplementedError(f"Unsupported element type: {elem_ty!r}")


def _ranked_tensor_type_to_shape_dtype(tensor_ty):
    try:
        shape = list(tensor_ty.shape)  # type: ignore[attr-defined]
        elem_ty = tensor_ty.element_type  # type: ignore[attr-defined]
    except AttributeError as e:
        ts = str(tensor_ty)
        if not (ts.startswith("tensor<") and ts.endswith(">")):
            raise ValueError(f"Unrecognized tensor type textual form: {ts}") from e
        core = ts[len("tensor<"): -1]
        dims, et = core.rsplit("x", 1)
        elem_ty = et
        shape = []
        for d in dims.split("x"):
            if d == "?":
                shape.append(-1)
            else:
                shape.append(int(d))
    shape = [int(d) if isinstance(d, int) else -1 for d in shape]
    dtype = _elemtype_to_torch_dtype(elem_ty)
    return shape, dtype


def _ranked_tensor_type_to_dummy(tensor_ty, is_fake: bool):
    import torch  # type: ignore
    from torch._subclasses.fake_tensor import FakeTensorMode  # type: ignore

    shape, dtype = _ranked_tensor_type_to_shape_dtype(tensor_ty)
    if is_fake:
        fake_mode = FakeTensorMode()
        return fake_mode.from_tensor(torch.empty(shape, dtype=dtype))
    return torch.empty(shape, dtype=dtype)


def _map_mlir_op_name_to_runtime_op(name: str) -> Op:
    m = {
        "stablehlo.dot_general": Op.matmul,
        "stablehlo.reshape": Op.reshape,
    }
    if name == "stablehlo.custom_call":
        if hasattr(Op, "custom_call"):
            return getattr(Op, "custom_call")
        raise NotImplementedError("stablehlo.custom_call 需要运行时支持 Op.custom_call")
    if name not in m:
        raise NotImplementedError(f"Unsupported op: {name}")
    return m[name]


def _top_module_op(module) -> Any:
    return module.operation


def _get_func_io(func_op) -> PyTuple[List[Any], List[Any]]:
    if not func_op.regions:
        raise ValueError("func.func has no regions")
    entry_block = func_op.regions[0].blocks[0]
    inputs = list(entry_block.arguments)
    ret_op = None
    for op in entry_block.operations:
        if getattr(op, "name", "") == "func.return":
            ret_op = op
            break
    if ret_op is None:
        for region in func_op.regions:
            for blk in region.blocks:
                for op in blk.operations:
                    if getattr(op, "name", "") == "func.return":
                        ret_op = op
                        break
                if ret_op:
                    break
            if ret_op:
                break
    if ret_op is None:
        raise ValueError("func.return not found in function body")
    outputs = list(ret_op.operands)
    return inputs, outputs


def _iter_ops_in_func(func_op):
    for region in func_op.regions:
        for blk in region.blocks:
            yield from blk.operations


def _func_candidates(mlir_module) -> List[Any]:
    top = _top_module_op(mlir_module)
    candidates: List[Any] = []
    for region in top.regions:
        for block in region.blocks:
            for op in block.operations:
                if getattr(op, "OPERATION_NAME", "") == "func.func":
                    candidates.append(op)
    return candidates


def _func_name_from_attr(func_op) -> Optional[str]:
    if hasattr(func_op, "attributes") and "sym_name" in func_op.attributes:
        val = str(func_op.attributes["sym_name"]).strip('"')
        return val
    return None


def _pick_default_func(candidates: List[Any]) -> Optional[Any]:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for f in candidates:
        name = _func_name_from_attr(f)
        if name in ("main", "forward"):
            return f
    return candidates[0]


def _get_func_op(mlir_module, func_name: Optional[str] = None):
    candidates = _func_candidates(mlir_module)
    if func_name is None:
        return _pick_default_func(candidates)
    for f in candidates:
        name = _func_name_from_attr(f)
        if name == func_name:
            return f
        if name is None and hasattr(f, "attributes") and "sym_name" in f.attributes:
            if str(f.attributes["sym_name"]) == f'"{func_name}"':
                return f
    return None


def build_executor_from_mlir_module(mlir_module, func_name: Optional[str] = None):
    import torch  # type: ignore
    
    # 确保方言已注册（处理 stablehlo 等方言）
    _register_dialects()

    func_op = _get_func_op(mlir_module, func_name)
    if func_op is None:
        raise ValueError(f"func.func @{func_name} not found")

    executor = GraphExecutor("mlir_graph_exec")
    env: Dict[Any, Node] = {}

    func_inputs, func_outputs = _get_func_io(func_op)
    params: List[Node] = []
    for arg in func_inputs:
        arg_ty = getattr(arg, "type")
        dummy = _ranked_tensor_type_to_dummy(arg_ty, False)
        val_node = executor.add_value_node(from_torch(dummy))
        env[arg] = val_node
        params.append(val_node)
    with executor:
        for val_node in params:
            executor.add_parameter(val_node)

        for op in _iter_ops_in_func(func_op):
            name = getattr(op, "name", "")
            if name == "func.return":
                continue

            runtime_op = _map_mlir_op_name_to_runtime_op(name)

            inputs: List[Node] = []
            for operand in op.operands:
                if operand not in env:
                    raise RuntimeError(f"Operand not ready for {name}")
                inputs.append(env[operand])

            results = list(op.results)
            if len(results) != 1:
                raise NotImplementedError(
                    f"{name} has {len(results)} results; only single-result ops supported"
                )

            out_ty = results[0].type
            out_dummy = _ranked_tensor_type_to_dummy(out_ty, True)

            node = executor.add_op_node(runtime_op, inputs, from_torch(out_dummy))
            env[results[0]] = node

        if not func_outputs:
            executor.set_return()
        else:
            executor.make_tuple([env[v] for v in func_outputs])
            executor.set_return()

    executor.dump_graph()
    executor.build()

    placeholder_nodes = [env[a] for a in func_inputs]

    def compiled_callable(*new_inputs: "torch.Tensor"):  # type: ignore[name-defined]
        if len(new_inputs) != len(placeholder_nodes):
            raise ValueError(
                f"Expected {len(placeholder_nodes)} inputs, but got {len(new_inputs)}"
            )
        for i, p_node in enumerate(placeholder_nodes):
            if p_node.output.is_tensor():
                update_tensor_data(p_node.output.to_tensor(), new_inputs[i])
            else:
                p_node.output = from_torch(new_inputs[i])
        result = executor.run()
        return to_torch(result)

    return compiled_callable


def run_stablehlo_to_mrt_passes(mlir_module) -> None:
    """将 StableHLO 模块通过 pass 管线转换为 MRT 方言。

    要求：mopt 的 Python 扩展已安装并注册方言/Pass；
    典型 pass 名称（根据 C++ 注册）：convert-reshape-to-mrt。
    """
    # 懒加载 LLVM 库（首次使用 MLIR 功能时）
    ensure_llvm_libs_loaded()
    
    # 注册必要的方言（包括 stablehlo 和 mopt）
    _register_dialects()
    
    try:
        # 触发方言与 Pass 的注册（mopt Python 扩展会在导入时注册）
        import mopt as _mopt  # noqa: F401
    except Exception:
        pass
    try:
        from mlir.passmanager import PassManager  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("MLIR Python bindings not available") from e

    # 常见的 pipeline 书写方式
    # 具体 pass 名在 mopt/lib/pass/README.md 中示例为 --convert-reshape-to-mrt
    pipeline = "builtin.module(convert-reshape-to-mrt)"
    pm = PassManager.parse(pipeline)
    pm.run(mlir_module)


def mlir_module_to_text(mlir_module) -> str:
    """将 MLIR 模块序列化为文本 IR。"""
    # 多数绑定下 str(module) 即为文本 IR
    try:
        return str(mlir_module)
    except Exception:
        # 兜底：通过 operation.print
        try:
            return mlir_module.operation.get_asm()  # type: ignore[attr-defined]
        except Exception as e:  # pragma: no cover
            raise RuntimeError("Failed to serialize MLIR module to text") from e


def parse_mlir_module_from_text(text: str):
    """从文本 IR 解析生成 MLIR 模块。"""
    # 懒加载 LLVM 库（首次使用 MLIR 功能时）
    ensure_llvm_libs_loaded()
    
    try:
        from mlir import ir  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("MLIR Python bindings not available") from e

    with ir.Context() as ctx:
        # 注册必要的方言（包括 stablehlo）
        _register_dialects(ctx)
        return ir.Module.parse(text)


