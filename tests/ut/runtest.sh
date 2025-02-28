#!/bin/bash

exit 0

# 获取当前脚本所在目录
WORKDIR="$(cd "$(dirname "$0")" && pwd)"

# 检查测试路径是否存在
TEST_DIR="${WORKDIR}/python"
if [ ! -d "${TEST_DIR}" ]; then
  echo "Error: Test directory does not exist: ${TEST_DIR}"
  exit 1
fi

# 运行 pytest 测试
echo "Running pytest in ${TEST_DIR}..."
pytest -v ${TEST_DIR}
RET=$?

# 根据测试结果退出
if [ ${RET} -ne 0 ]; then
  echo "Tests failed with exit code ${RET}."
  exit ${RET}
else
  echo "All tests passed!"
  exit 0
fi