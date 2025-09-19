# Run UT testcases
set -e

BASEPATH=$(
  cd "$(dirname "$0")"
  pwd
)
PROJECT_PATH=${BASEPATH}/../../..
if [ $BUILD_PATH ]; then
  echo "BUILD_PATH = $BUILD_PATH"
else
  BUILD_PATH=${PROJECT_PATH}/build
  echo "BUILD_PATH = $BUILD_PATH"
fi
cd ${BUILD_PATH}/tests/ut/cpp

TEST_CASES=(
    "./ut_storage_test_obj"
    "./hardware_cpu_test_obj"
)

set +e

RET=0
echo "=============================="
for test_case in "${TEST_CASES[@]}"; do
  echo "=== Running $test_case ==="
  $test_case
  status=$?
  if [ $status != 0 ]; then
    RET=$status
    exit $RET
  fi
done

echo "All testcases completed."
echo "=============================="
cd -
exit $RET
