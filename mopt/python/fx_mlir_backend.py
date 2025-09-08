import os
import ctypes
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from dapy.ir import GraphExecutor, Op

# MLIR Python 绑定
from mlir import ir
from mlir.dialects import func as func_d, tosa as tosa_d
from mlir import passmanager

_GLOBAL_GRAPH_ID = 0


def _next_unique_graph_id():
    global _GLOBAL_GRAPH_ID
    _GLOBAL_GRAPH_ID += 1
    return _GLOBAL_GRAPH_ID


# 将 TOSA op 名映射到 dapy.ir 的 Op
TOSA_OP_MAP = {
    "tosa.add": Op.add,
    # 可逐步扩展：
    # "tosa.mul": Op.mul,
    # "tosa.sub": Op.sub,
    # "tosa.negate": Op.neg,
    # "tosa.reshape": Op.reshape,
    # "tosa.transpose": Op.transpose,
    # "tosa.concat": Op.concat,
    # "tosa.sigmoid": Op.sigmoid,
    # "tosa.clamp": Op.relu,  # 仅示例，严格应实现上下界裁剪
}


def _value_dtype_to_numpy_dtype(mlir_type: ir.Type) -> np.dtype:
    """
    从 MLIR 张量元素类型推断 numpy dtype。
    仅实现最小子集：f32、f16、bf16、i32、i64、i8、u8。
    如需更多类型请补充。
    """
    # 期望是 RankedTensorType 或 UnrankedTensorType
    # 获取元素类型
    try:
        elem_ty = mlir_type.element_type
    except Exception:
        # 不是张量类型，默认 float32
        return np.float32

    name = str(elem_ty)
    if name in ("f32", "tensor<f32>"):
        return np.float32
    if name in ("f16", "tensor<f16>"):
        return np.float16
    if name in ("bf16", "tensor<bf16>"):
        return np.dtype("bfloat16")
    if name in ("i64", "tensor<i64>"):
        return np.int64
    if name in ("i32", "tensor<i32>"):
        return np.int32
    if name in ("i8", "tensor<i8>"):
        return np.int8
    if name in ("ui8", "u8", "tensor<u8>"):
        return np.uint8
    # 默认 float32
    return np.float32


def _shape_from_tensor_type(t: ir.Type) -> Tuple[int, ...] | None:
    """
    若为 RankedTensorType 则返回形状，否则返回 None（不定形状）。
    仅用于为参数占位构造一个 0 大小的缓冲区，运行期会用真实输入覆盖。
    """
    try:
        # 某些绑定下通过 .shape 或 .sizes
        shape = tuple(int(d) for d in t.shape)  # 可能包含 -1（未知）
        return shape
    except Exception:
        return None


def _empty_buffer_for_arg(arg: ir.Value) -> np.ndarray:
    """
    为函数参数创建一个最小可用的 numpy 缓冲区，用于 add_const。
    - 若形状已知且无 -1：创建 zeros(shape, dtype)。
    - 若形状未知或含有 -1：创建一个 size=0 的一维数组，占位即可；运行期会 update_data。
    """
    t = arg.type
    dtype = _value_dtype_to_numpy_dtype(t)
    shape = _shape_from_tensor_type(t)
    if shape is None or any(d < 0 for d in shape):
        return np.zeros((0,), dtype=dtype)
    else:
        return np.zeros(shape, dtype=dtype)


def _build_executor_from_tosa_module(m: ir.Module) -> Tuple[GraphExecutor, List[Any]]:
    """
    使用 MLIR 原生结构遍历 TOSA 模块，构建 GraphExecutor。
    返回 (executor, param_handles)，其中 param_handles 与函数 entry block 参数顺序一致。
    注意：不再使用 add_const(None)。改为为每个参数构造 numpy 占位缓冲区。
    """
    executor = GraphExecutor(f"tosa_graph_{_next_unique_graph_id()}")

    # env: MLIR Value -> GraphExecutor 句柄
    env: Dict[ir.Value, Any] = {}
    param_handles: List[Any] = []

    with executor:
        # 找 @main（若没有则取第一个 func）
        main = None
        for op in m.body.operations:
            if isinstance(op, func_d.FuncOp) and op.sym_name.value == "main":
                main = op
                break
        if main is None:
            for op in m.body.operations:
                if isinstance(op, func_d.FuncOp):
                    main = op
                    break
        if main is None:
            raise ValueError("未找到函数（func.func）")

        if len(main.body.blocks) == 0:
            raise ValueError("函数体为空")
        entry = main.body.blocks[0]

        # 为每个参数创建 numpy 占位缓冲区 -> add_const(buffer) -> add_parameter(handle)
        for arg in entry.arguments:
            buf = _empty_buffer_for_arg(arg)  # numpy 数组（py::buffer）
            ph = executor.add_const(buf)      # 支持 py::buffer
            executor.add_parameter(ph)
            env[arg] = ph
            param_handles.append(ph)

        # 遍历操作
        for op in entry.operations:
            # 终结符：func.return
            if isinstance(op, func_d.ReturnOp):
                outs = []
                for v in op.operands:
                    if v not in env:
                        raise ValueError(f"return 使用了未定义的值: {v}")
                    outs.append(env[v])
                _ = executor.make_tuple(outs)
                executor.set_return()
                continue

            opname = op.operation.name  # 例如 "tosa.add"

            # 常量 tosa.const（可选实现；此处简单支持 dense 常量）
            if opname == "tosa.const":
                value_attr = op.attributes.get("value", None)
                if value_attr is None:
                    raise ValueError("tosa.const 缺少 value 属性")
                # 不同绑定的 DenseElementsAttr 到 numpy 的转换接口不同。
                # 典型方式：value_attr is a DenseElementsAttr with .numpy()
                try:
                    np_val = value_attr.numpy()  # 如果支持，直接得到 ndarray
                except Exception:
                    # 回退：通过 str 解析不可靠，建议按你的绑定实现。
                    raise NotImplementedError("请在此处按你的 MLIR 绑定实现 DenseElementsAttr -> numpy 的转换。")

                c_handle = executor.add_const(np_val)
                # tosa.const 通常有一个 result
                if len(op.results) != 1:
                    raise ValueError("tosa.const 结果数异常")
                env[op.results[0]] = c_handle
                continue

            # 其他 TOSA 算子
            if opname in TOSA_OP_MAP:
                inputs = []
                for v in op.operands:
                    if v not in env:
                        raise ValueError(f"{opname} 引用了未定义的值: {v}")
                    inputs.append(env[v])
                out_handle = executor.add_op(TOSA_OP_MAP[opname], inputs)
                if len(op.results) == 1:
                    env[op.results[0]] = out_handle
                else:
                    raise NotImplementedError(f"{opname} 多输出尚未支持")
                continue

            raise NotImplementedError(f"暂不支持的 op: {opname}")

    executor.dump_graph()
    executor.build()
    return executor, param_handles


def run_replace_add_with_mul_pass(module: ir.Module):
    plugin_path = os.getenv("MLIR_PASS_PLUGIN")
    if plugin_path:
        # 加载共享库，触发 PassRegistration 静态注册
        try:
            ctypes.CDLL(plugin_path)
        except OSError as e:
            raise RuntimeError(f"加载插件动态库失败: {plugin_path}\n{e}")

    pm = passmanager.PassManager.parse("func.func(replace-tosa-add-with-mul)")
    pm.run(module)


def backend(gm, example_inputs: List[torch.Tensor]):
    """
    TOSA 后端：忽略 gm，从 TOSA MLIR 文本/文件解析为 MLIR 模块，并构建 GraphExecutor。
    - 设置环境变量 TOSA_MLIR_PATH 指向你的 .mlir 文件，若未设置则使用一个内置示例（tosa.add）。
    - 返回的 callable 接收与函数参数同数目的 torch.Tensor，并返回 torch.Tensor 或 tuple。
    """
    # 优先从文件读取
    mlir_path = os.getenv("TOSA_MLIR_PATH", "").strip()
    if mlir_path and os.path.isfile(mlir_path):
        with open(mlir_path, "r", encoding="utf-8") as f:
            mlir_text = f.read()
    else:
        # 内置最小示例：a + b
        mlir_text = """
func.func @main(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {
  %0 = tosa.add %arg0, %arg1 : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}
""".strip()

    # 解析 MLIR
    with ir.Context() as ctx:
        # 视版本而定，部分环境无需手动注册
        # 如果你的绑定要求显式注册，可保留以下调用
        try:
            tosa_d.register_dialect()
        except Exception:
            pass
        try:
            func_d.register_dialect()
        except Exception:
            pass
        module = ir.Module.parse(mlir_text)
        run_replace_add_with_mul_pass(module)

    # 构建执行器
    executor, param_handles = _build_executor_from_tosa_module(module)

    def compiled_callable(*new_inputs: torch.Tensor):
        if len(new_inputs) != len(param_handles):
            raise ValueError(f"期望 {len(param_handles)} 个输入，但收到 {len(new_inputs)} 个")

        # 将输入更新到 parameter 句柄
        numpy_inputs = [t.detach().cpu().numpy() for t in new_inputs]
        for h, npv in zip(param_handles, numpy_inputs):
            h.update_data(npv)

        # 执行
        result_np = executor.run()
        result_torch = tuple(torch.from_numpy(item) for item in result_np)
        return result_torch

    return compiled_callable
