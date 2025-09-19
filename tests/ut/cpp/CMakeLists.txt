check_debug_log_out()

include(FetchContent)
if(ENABLE_GITEE)
  set(PKG_GIT_REPO https://github.com/google/googletest.git)
else()
  set(PKG_GIT_REPO https://gitee.com/mirrors/googletest.git)
endif()
FetchContent_Declare(
    googletest
    GIT_REPOSITORY ${PKG_GIT_REPO}
    GIT_TAG        release-1.12.1
)
FetchContent_MakeAvailable(googletest)

message(STATUS "Build UT testcases")
include_directories(${PROJECT_SOURCE_DIR}/inferrt/src)
file(GLOB_RECURSE IR_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "../../../inferrt/src/ir/tensor/*.cc"
        )
add_library(ut_ir_static STATIC ${IR_SRC_LIST})

add_executable(ut_storage_test_obj ./ir/storage_test.cc)
target_link_libraries(ut_storage_test_obj
  PRIVATE
  ut_ir_static
  GTest::gtest_main
)
add_test(NAME ut_storage_test COMMAND ut_storage_test_obj)


if(ENABLE_ASCEND)
  message(STATUS "Backend Ascend enabled")
  if(DEFINED ENV{ASCEND_CUSTOM_PATH})
    set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
  else()
    set(ASCEND_PATH /usr/local/Ascend)
  endif()

  message("Note compile ascend path: ${ASCEND_PATH}")
  include_directories(${ASCEND_PATH}/latest/include/)
  link_directories(${ASCEND_PATH}/latest/lib64/)

  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ldl")

  add_executable(hardware_ascend_test_obj ./hardware/hardware_test.cc)
  target_link_libraries(hardware_ascend_test_obj hardware_ascend_obj)

  add_test(NAME hardware_ascend_test COMMAND hardware_ascend_test_obj)
else()
  message("Note ascend backend is disabled")
endif()


if(ENABLE_CPU)
  message(STATUS "Backend CPU enabled")
  add_executable(hardware_cpu_test_obj ./hardware/hardware_cpu_test.cc)
  target_link_libraries(hardware_cpu_test_obj hardware_cpu_obj)
  add_test(NAME hardware_cpu_test COMMAND hardware_cpu_test_obj)
else()
  message("Note cpu backend is disabled")
endif()
