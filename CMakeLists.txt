cmake_minimum_required(VERSION 3.20)
project(InferVK LANGUAGES C CXX VERSION 0.5.2)

set(INFERVK_LICENSE "AGPL-3.0-only")

# ---- identity ----
# VERSIONING.md §9: one string, three renderings. Rendered here into build/generated/
# infervk_product.h so the front ends never carry a hand-written version number.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Product.cmake)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(INFERVK_BUILD_CLI "Build the infervk command line tool" ON)
option(INFERVK_BUILD_SERVER "Build the infervk-server HTTP API" ON)

find_program(GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin")
if(NOT GLSLC)
    message(FATAL_ERROR "glslc not found; set VULKAN_SDK or add glslc to PATH")
endif()
set(VK_SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/Modules/GPU/shaders)
set(VK_SHADER_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${VK_SHADER_DIR})
set(VK_SPVS "")

# manifest.txt is the single source of truth for both the build and the runtime cache:
# "<output.spv> <source.comp> [DEFINE=VALUE ...]" per line. Adding a shader never means
# touching CMake again.
configure_file(${VK_SHADER_SRC}/manifest.txt ${VK_SHADER_DIR}/manifest.txt COPYONLY)
file(STRINGS ${VK_SHADER_SRC}/manifest.txt SHADER_RECIPES)
foreach(RECIPE IN LISTS SHADER_RECIPES)
    string(STRIP "${RECIPE}" RECIPE)
    if(RECIPE STREQUAL "" OR RECIPE MATCHES "^#")
        continue()
    endif()
    separate_arguments(PARTS UNIX_COMMAND "${RECIPE}")
    list(GET PARTS 0 OUT)
    list(GET PARTS 1 SRC)
    list(LENGTH PARTS NPARTS)
    set(DEFS "")
    if(NPARTS GREATER 2)
        list(SUBLIST PARTS 2 -1 RAWDEFS)
        foreach(DEF IN LISTS RAWDEFS)
            list(APPEND DEFS "-${DEF}")
        endforeach()
    endif()
    set(SPV ${VK_SHADER_DIR}/${OUT})
    add_custom_command(OUTPUT ${SPV}
        COMMAND ${GLSLC} --target-env=vulkan1.1 ${DEFS} ${VK_SHADER_SRC}/${SRC} -o ${SPV}
        DEPENDS ${VK_SHADER_SRC}/${SRC} ${VK_SHADER_SRC}/manifest.txt
        COMMENT "glslc ${SRC} -> ${OUT}")
    list(APPEND VK_SPVS ${SPV})
endforeach()

# ---- core: the SDXL pipeline as a library, no CLI, no sockets ----
add_library(infervkcore STATIC
    src/Modules/Diffusion/infervk.cpp
    src/Modules/Diffusion/Mmdit.cpp
    src/Modules/Diffusion/ThreeD.cpp
    src/Modules/Diffusion/Mesh.cpp
    src/Modules/Diffusion/MeshCoords.cpp
    src/Modules/Diffusion/DinoV3.cpp
    src/Modules/Diffusion/SparseDit.cpp
    src/Modules/Diffusion/Safetensors.cpp
    src/Modules/Diffusion/GenParams.cpp
    src/Modules/Diffusion/ModelSet.cpp
    src/Modules/Audio/Wav.cpp
    src/Modules/Audio/Dsp.cpp
    src/Modules/Audio/SaTokenizer.cpp
    src/Modules/Audio/sa_t5.cpp
    src/Modules/Audio/sa_gen.cpp
    src/Modules/Audio/SaVae.cpp
    src/Modules/Audio/SaDit.cpp
    src/Modules/Audio/sa_lm.cpp
    src/Modules/Audio/sa_depth.cpp
    src/Modules/Audio/sa_bpe.cpp
    src/Modules/Lm/LmConfig.cpp
    src/Modules/Lm/LmTokenizer.cpp
    src/Modules/Lm/LmModel.cpp
    src/Modules/Model/Gguf.cpp
    src/Modules/GPU/gpu_ops.cpp
    src/Modules/GPU/fused_attn.cpp
    src/Modules/GPU/vk_engine.cpp
    src/Modules/GPU/ShaderCache.cpp
    src/Modules/GPU/volk/volk.c
    src/Modules/Core/Tensor.cpp
    ${VK_SPVS}
)
target_include_directories(infervkcore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/Modules/Diffusion
    ${CMAKE_BINARY_DIR}/generated
    "$ENV{VULKAN_SDK}/Include"
    ${CMAKE_CURRENT_SOURCE_DIR}/src/Modules/GPU/volk
    ${CMAKE_CURRENT_SOURCE_DIR}/src/Modules/GPU
)
target_compile_definitions(infervkcore PUBLIC VK_NO_PROTOTYPES)
if(MSVC)
    target_compile_options(infervkcore PRIVATE /O2 /W3)
else()
    target_compile_options(infervkcore PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
endif()
if(WIN32)
    target_link_libraries(infervkcore PUBLIC shell32)
endif()

# ---- licensing ----
# AGPL-3.0-only covers everything in src/ except the vendored volk, which stays MIT.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE DESTINATION .)
set(INFERVK_AGPL_NOTE "InferVK is free software under the GNU Affero GPL v3.0; see LICENSE. Network users must be offered the source (AGPLv3 section 13). volk (src/Modules/GPU/volk) is MIT-licensed.")

# ---- cli ----
if(INFERVK_BUILD_CLI)
    add_executable(infervk src/Modules/Diffusion/main.cpp)
    target_link_libraries(infervk PRIVATE infervkcore)
    if(MSVC)
        target_compile_options(infervk PRIVATE /O2 /W3)
    else()
        target_compile_options(infervk PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()

    add_executable(infervk-lm src/Modules/Lm/main.cpp)
    target_link_libraries(infervk-lm PRIVATE infervkcore)
    if(MSVC)
        target_compile_options(infervk-lm PRIVATE /O2 /W3)
    else()
        target_compile_options(infervk-lm PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()

    # Local 3D mesh stage: SDF -> marching tetrahedra -> glTF/PLY
    add_executable(infervk-3d src/Modules/Diffusion/mesh_main.cpp)
    target_link_libraries(infervk-3d PRIVATE infervkcore)
    if(MSVC)
        target_compile_options(infervk-3d PRIVATE /O2 /W3)
    else()
        target_compile_options(infervk-3d PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()

    # Stable Audio Open Small: text -> 44.1 kHz stereo
    add_executable(infervk-audio src/Modules/Audio/main.cpp)
    target_link_libraries(infervk-audio PRIVATE infervkcore)
    if(MSVC)
        target_compile_options(infervk-audio PRIVATE /O2 /W3)
    else()
        target_compile_options(infervk-audio PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

# ---- http server: same core, thin socket layer ----
if(INFERVK_BUILD_SERVER)
    add_executable(infervk-server src/Modules/Server/server.cpp)
    target_link_libraries(infervk-server PRIVATE infervkcore)
    if(WIN32)
        target_link_libraries(infervk-server PRIVATE ws2_32)
    endif()
    if(MSVC)
        target_compile_options(infervk-server PRIVATE /O2 /W3)
    else()
        target_compile_options(infervk-server PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

# ---- tools: read-only diagnostics ----
# These four are scratch harnesses, not part of the engine, and they are not tracked, so a fresh
# checkout may legitimately lack them. Guard on existence instead of failing the whole configure.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/vkbudget.cpp)
    add_executable(vkbudget tools/vkbudget.cpp)
    target_link_libraries(vkbudget PRIVATE infervkcore)
endif()

# ---- SparseDiT window-partition reference check (CPU only) ----
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/spdit_ref.cpp)
    add_executable(spdit_ref tools/spdit_ref.cpp)
    target_link_libraries(spdit_ref PRIVATE infervkcore)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/spdit_fwd_ref.cpp)
    add_executable(spdit_fwd_ref tools/spdit_fwd_ref.cpp)
    target_link_libraries(spdit_fwd_ref PRIVATE infervkcore)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/ggufinfo.cpp)
    add_executable(ggufinfo tools/ggufinfo.cpp)
    target_link_libraries(ggufinfo PRIVATE infervkcore)
endif()

# ---- tests ----
# Every harness under tests/ is an untracked scratch file, so a checkout may bring none of them.
# Each target is therefore guarded: a missing test file skips its target instead of breaking the
# whole configure (which is how a cleaned tree used to fail).
function(ofc_test name)
    set(srcs ${ARGN})
    foreach(s ${srcs})
        if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${s})
            message(STATUS "skip ${name}: ${s} not present")
            return()
        endif()
    endforeach()
    add_executable(${name} ${srcs})
    target_link_libraries(${name} PRIVATE infervkcore)
endfunction()

# ---- host-side allocator property test ----
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/lolavamem_test.cpp)
    add_executable(lolavamem_test tests/lolavamem_test.cpp src/Modules/GPU/lolavamem.cpp)
    target_include_directories(lolavamem_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

# ---- audio module: pure CPU, links nothing GPU ----
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/audio_test.cpp)
    add_executable(audio_test tests/audio_test.cpp src/Modules/Audio/Wav.cpp src/Modules/Audio/Dsp.cpp)
    target_include_directories(audio_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

ofc_test(fused_attn_test      tests/fused_attn_test.cpp)
ofc_test(gemm_q8_bench        tests/gemm_q8_bench.cpp)
ofc_test(marching_cubes_test  tests/marching_cubes_test.cpp)
ofc_test(grid_sample_test     tests/grid_sample_test.cpp)
ofc_test(rope_test            tests/rope_test.cpp)
ofc_test(im2col_test          tests/im2col_test.cpp)
ofc_test(shader_cache_test    tests/shader_cache_test.cpp)

# ---- install: binaries plus the GLSL sources the runtime cache compiles on first use ----
if(INFERVK_BUILD_CLI)
    install(TARGETS infervk infervk-lm infervk-3d infervk-audio RUNTIME DESTINATION bin)
endif()
if(INFERVK_BUILD_SERVER)
    install(TARGETS infervk-server RUNTIME DESTINATION bin)
endif()
install(FILES ${VK_SHADER_SRC}/manifest.txt DESTINATION share/infervk/shaders)
install(DIRECTORY ${VK_SHADER_SRC}/ DESTINATION share/infervk/shaders FILES_MATCHING PATTERN "*.comp")

# ---- release package: launchers + binaries + docs + web UI + shaders ----
# The source tree never ships ready-to-run launchers. They are kept as templates
# in packaging/ and installed at the package root, where every path is relative
# to the package itself instead of the build tree.
install(DIRECTORY ${VK_SHADER_DIR}/ DESTINATION share/infervk/shaders
        FILES_MATCHING PATTERN "*.spv")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/webui/ DESTINATION webui
        PATTERN "DESIGN.md" EXCLUDE
        PATTERN "_assets.html" EXCLUDE)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/README.txt DESTINATION .)
if(WIN32)
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/infervk.cmd
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/start-server.cmd
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/stop-server.cmd
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/start-server.ps1
        DESTINATION .)
else()
    install(PROGRAMS
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/unix/infervk
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/unix/start-server.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/packaging/unix/stop-server.sh
        DESTINATION .)
endif()

set(CPACK_PACKAGE_NAME "InferVK")
set(CPACK_PACKAGE_VENDOR "SegmentationFish")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "GPU-accelerated SDXL / LLM / audio inference engine")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
if(WIN32)
    set(CPACK_GENERATOR "ZIP")
    set(CPACK_PACKAGE_FILE_NAME "InferVK-${PROJECT_VERSION}-win64")
elseif(APPLE)
    set(CPACK_GENERATOR "TGZ")
    set(CPACK_PACKAGE_FILE_NAME "InferVK-${PROJECT_VERSION}-macos")
else()
    set(CPACK_GENERATOR "TGZ")
    set(CPACK_PACKAGE_FILE_NAME "InferVK-${PROJECT_VERSION}-linux")
endif()

# Source release: the whole tree minus build products, local launchers and scratch data.
# CPack's source generator does not honour .gitignore, so the exclusions are explicit.
set(CPACK_SOURCE_GENERATOR "ZIP;TGZ")
set(CPACK_SOURCE_PACKAGE_FILE_NAME "InferVK-${PROJECT_VERSION}-src")
set(CPACK_SOURCE_IGNORE_FILES
    "/\\\\.git/"
    "/\\\\.workbuddy/"
    "/build/"
    "/cmake-build-.*/"
    "/output/"
    "/input/"
    "/tools/tmp/"
    "/shaders$"
    "/bin/"
    "/start-infervk-server\\\\.cmd$"
    "/stop-infervk-server\\\\.cmd$"
    "\\\\.spv$"
    "\\\\.exe$"
    "\\\\.obj$"
    "\\\\.o$"
    "\\\\.log$"
    "\\\\.png$"
    "\\\\.jpg$"
    "\\\\.f32$"
    "\\\\.bin$"
)
include(CPack)
