import os
import sys

# 获取当前执行目录的绝对路径
current_dir = os.path.abspath(os.getcwd())

# 设置环境变量 PYTHONPATH
os.environ["PYTHONPATH"] = current_dir + "/mindformers"

# 动态修改 sys.path
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 打印信息以确认设置
print("PYTHONPATH is set to:", os.environ["PYTHONPATH"])
print("sys.path updated:", sys.path)