add_library(ggml-fitq STATIC
    fitq-codec.cpp
    fitq-avx2.cpp
    fitq2-codec.cpp
    fitq2-avx2.cpp
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256/sha256.c
)
target_compile_features(ggml-fitq PUBLIC cxx_std_17)
target_include_directories(ggml-fitq PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/vendor/nlohmann
    ${CMAKE_SOURCE_DIR}/vendor/hash
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256
)
set_target_properties(ggml-fitq PROPERTIES POSITION_INDEPENDENT_CODE ON)
