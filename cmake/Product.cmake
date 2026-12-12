# Product line selection and version rendering — see VERSIONING.md.
#
# One build tree produces exactly one product line. The version is a 16.8.4 mixed-radix
# dial: MAJOR is hexadecimal (and selects the codename), MINOR is octal, PATCH is
# quaternary. `rev` is the only comparable value; `mirror` is the decimal spelling that
# build systems consume; `dial` is what humans read.
#
#   cmake -S . -B build-roc -DINFERVK_PRODUCT=ROC

set(INFERVK_PRODUCT "VK" CACHE STRING "Product line to build (VK, ROC)")
set_property(CACHE INFERVK_PRODUCT PROPERTY STRINGS VK ROC)

# ---------------------------------------------------------------- per-line table
# <line>_name   product name shown to users
# <line>_bin    binary stem (infervk -> inferroc)
# <line>_ver    MAJOR.MINOR.PATCH, MAJOR in hexadecimal
# <line>_stage  cold | smolder | kindle | blaze | banked   (VERSIONING.md §6)
# <line>_flare  0-8 upgrade blast radius                   (VERSIONING.md §7)

set(_p_name_VK  "InferVK")
set(_p_bin_VK   "infervk")
# 0.4.6 was the shipped spelling but has PATCH=6, which the quaternary dial cannot express.
# 0.5.2 is the same rev (0*32+5*4+2 = 0*32+4*4+6 = 22): a normalisation of that release, not a
# new one. See CHANGELOG 0.5.2 and VERSIONING.md §11.
set(_p_ver_VK   "0.5.2")
set(_p_stage_VK "banked")
set(_p_flare_VK 1)          # last release was bit-exact refactoring; set per release

set(_p_name_ROC  "InferROC")
set(_p_bin_ROC   "inferroc")
set(_p_ver_ROC   "0.0.1")
set(_p_stage_ROC "smolder")
set(_p_flare_ROC 0)         # new product line, no artifact contract changes

# ---------------------------------------------------------------- name pools
# Sixteen entries each, indexed by the hexadecimal MAJOR digit. A name is never reused
# across lines and never reused within a line.
set(_pool_VK
    Etna Agung Bromo Cotopaxi Damavand Fuji Grimsvotn Hekla
    Ijen Jorullo Krakatoa Langila Merapi Nyiragongo Lengai Pinatubo)
set(_pool_ROC
    Bulldozer Piledriver Steamroller Excavator Polaris Backhoe Dragline Grader
    Trencher Scraper Clamshell Paver Skidder Ripper Loader Rockwheel)

# ---------------------------------------------------------------- resolve
if(NOT DEFINED _p_name_${INFERVK_PRODUCT})
    message(FATAL_ERROR "unknown INFERVK_PRODUCT '${INFERVK_PRODUCT}' (known: VK, ROC)")
endif()

set(INFERVK_PRODUCT_NAME  "${_p_name_${INFERVK_PRODUCT}}")
set(INFERVK_BIN_STEM      "${_p_bin_${INFERVK_PRODUCT}}")
set(INFERVK_STAGE         "${_p_stage_${INFERVK_PRODUCT}}")
set(INFERVK_FLARE         ${_p_flare_${INFERVK_PRODUCT}})

set(_ver "${_p_ver_${INFERVK_PRODUCT}}")
string(REPLACE "." ";" _parts "${_ver}")
list(GET _parts 0 _maj_hex)
list(GET _parts 1 _min)
list(GET _parts 2 _pat)

math(EXPR _maj "0x${_maj_hex}" OUTPUT_FORMAT DECIMAL)
math(EXPR _rev "${_maj} * 32 + ${_min} * 4 + ${_pat}" OUTPUT_FORMAT DECIMAL)

list(LENGTH _pool_${INFERVK_PRODUCT} _pool_len)
if(_maj GREATER_EQUAL _pool_len)
    message(FATAL_ERROR
        "${INFERVK_PRODUCT_NAME} generation ${_maj_hex} (${_maj}) has no codename: the pool "
        "holds ${_pool_len} names. Add the next cycle's pool to cmake/Product.cmake "
        "before bumping MAJOR past the last entry.")
endif()
list(GET _pool_${INFERVK_PRODUCT} ${_maj} INFERVK_GENERATION)

# Generation 0 may carry a decimal PATCH (VERSIONING.md §11) for legacy releases such as the
# old 0.4.6 spelling; the radix check is skipped there. Generation 0 release strings written
# from now on should still fit the dial (0.5.2 over 0.4.6). Everything else must fit the radix.
if(NOT _maj EQUAL 0)
    if(_min GREATER 7)
        message(FATAL_ERROR "${INFERVK_PRODUCT_NAME} ${_ver}: MINOR is octal, max 7")
    endif()
    if(_pat GREATER 3)
        message(FATAL_ERROR "${INFERVK_PRODUCT_NAME} ${_ver}: PATCH is quaternary, max 3")
    endif()
endif()

set(INFERVK_VERSION_DIAL   "${_ver}")
set(INFERVK_VERSION_MIRROR "${_maj}.${_min}.${_pat}")

# ---------------------------------------------------------------- ash fingerprint
# Seven hex digits over the compatibility surface: shaders and the weight loader.
if(NOT INFERVK_ASH)
    execute_process(
        COMMAND git log -1 --format=%h -- src/Modules/GPU/shaders src/Modules/Model
                src/Modules/GPU/ShaderCache.cpp
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE _ash OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_ash STREQUAL "")
        set(_ash "0000000")
    endif()
else()
    set(_ash "${INFERVK_ASH}")
endif()
set(INFERVK_ASH "${_ash}")

message(STATUS "${INFERVK_PRODUCT_NAME} ${INFERVK_VERSION_DIAL} \"${INFERVK_GENERATION}\" "
               "${INFERVK_STAGE} F${INFERVK_FLARE} ash ${INFERVK_ASH} (rev ${_rev})")

configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/infervk_product.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/infervk_product.h"
    @ONLY)
