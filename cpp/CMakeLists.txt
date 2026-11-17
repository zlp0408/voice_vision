cmake_minimum_required(VERSION 3.10)
project(voice_vision CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# RKLLM 运行时在 lib/ 下，编译和运行都靠它
set(RKLLM_LIB ${CMAKE_CURRENT_SOURCE_DIR}/lib/librkllmrt.so)
if(NOT EXISTS ${RKLLM_LIB})
    message(FATAL_ERROR
        "找不到 ${RKLLM_LIB}\n"
        "这个文件随仓库分发，如果你 clone 时没拿到，"
        "请从 Rockchip 的 rkllm-runtime 里复制 Linux/librkllm_api/aarch64/librkllmrt.so")
endif()

# --- llm_demo：千问管道程序 ---
add_executable(llm_demo llm_demo.cpp)
target_include_directories(llm_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(llm_demo PRIVATE ${RKLLM_LIB})

# --- vl_probe：多模态输入探针 ---
add_executable(vl_probe vl_probe.cpp)
target_include_directories(vl_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vl_probe PRIVATE ${RKLLM_LIB})

# 编译后提示怎么运行
add_custom_command(TARGET llm_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo
            "编译完成。运行时记得带库路径：LD_LIBRARY_PATH=../lib ./llm_demo ...")
