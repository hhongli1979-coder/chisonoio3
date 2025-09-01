check_debug_log_out()

file(GLOB_RECURSE IR_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
add_library(mrt_ir_obj STATIC ${IR_SRC_FILES})

if(ENABLE_ASCEND)
  target_link_libraries(mrt_ir_obj hardware_ascend_obj)
endif()
