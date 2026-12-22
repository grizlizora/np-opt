cmake_minimum_required(VERSION 3.15)
project(hgs_bridge LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

set(HGS_SPARSE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/hgs-cvrp-sparse/Program")
set(HGS_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build/hgs-cvrp")
set(OPT_FLAGS "$<IF:$<CXX_COMPILER_ID:MSVC>,/O2;/DNDEBUG,-O3;-DNDEBUG>")

add_library(hgscvrp_sparse STATIC
    "${HGS_SPARSE_DIR}/AlgorithmParameters.cpp"
    "${HGS_SPARSE_DIR}/Genetic.cpp"
    "${HGS_SPARSE_DIR}/Individual.cpp"
    "${HGS_SPARSE_DIR}/LocalSearch.cpp"
    "${HGS_SPARSE_DIR}/Params.cpp"
    "${HGS_SPARSE_DIR}/Population.cpp"
    "${HGS_SPARSE_DIR}/Split.cpp"
)
target_include_directories(hgscvrp_sparse PUBLIC "${HGS_SPARSE_DIR}")
target_compile_options(hgscvrp_sparse PRIVATE ${OPT_FLAGS})

add_library(hgs_bridge SHARED hgs_bridge.cpp hgs_session.cpp)
target_include_directories(hgs_bridge PRIVATE "${HGS_SPARSE_DIR}")
target_compile_options(hgs_bridge PRIVATE ${OPT_FLAGS})
target_link_libraries(hgs_bridge PRIVATE hgscvrp_sparse)
set_target_properties(hgs_bridge PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${HGS_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${HGS_OUT_DIR}"
)
