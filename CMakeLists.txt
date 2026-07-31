cmake_minimum_required(VERSION 3.20)
project(puzzle_native VERSION 0.1.0 LANGUAGES CXX)

# 原生核心采用 C++17，只依赖 OpenCV 的基础图像模块和 nlohmann/json。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)
find_package(nlohmann_json CONFIG REQUIRED)

set(PUZZLE_SOURCES
    native/src/api.cpp
    native/src/image_pipeline.cpp
    native/src/geometry.cpp
    native/src/white_solver.cpp
    native/src/poker_solver.cpp
    native/src/debug_render.cpp
)

# 动态库暴露稳定 C ABI；命令行程序和 Python ctypes 都通过该接口调用。
add_library(puzzle_native SHARED ${PUZZLE_SOURCES})
if(WIN32)
    set_target_properties(puzzle_native PROPERTIES PREFIX "")
endif()
target_compile_definitions(puzzle_native PRIVATE PUZZLE_NATIVE_BUILD)
target_include_directories(puzzle_native PUBLIC native/include PRIVATE native/src)
target_link_libraries(puzzle_native PRIVATE ${OpenCV_LIBS} nlohmann_json::nlohmann_json)

add_executable(puzzle_native_cli native/src/cli.cpp)
target_include_directories(puzzle_native_cli PRIVATE native/include)
target_link_libraries(puzzle_native_cli PRIVATE puzzle_native)

install(TARGETS puzzle_native puzzle_native_cli
    RUNTIME DESTINATION .
    LIBRARY DESTINATION .
    ARCHIVE DESTINATION lib
)

if(MINGW)
    target_link_options(puzzle_native PRIVATE -static-libgcc -static-libstdc++)
    target_link_options(puzzle_native_cli PRIVATE -static-libgcc -static-libstdc++)
endif()

include(CTest)
if(BUILD_TESTING)
    # geometry.cpp 单独加入测试目标，用合成几何验证关键搜索约束。
    add_executable(puzzle_native_tests tests/native_tests.cpp native/src/geometry.cpp)
    target_include_directories(puzzle_native_tests PRIVATE native/include native/src)
    target_link_libraries(puzzle_native_tests PRIVATE puzzle_native ${OpenCV_LIBS})
    add_test(NAME puzzle_native_tests COMMAND puzzle_native_tests)
    install(TARGETS puzzle_native_tests RUNTIME DESTINATION .)
endif()
