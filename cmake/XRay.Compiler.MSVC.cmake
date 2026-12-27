include_guard()

# The MSVC compiler settings:
# Set properties:
set(CMAKE_VS_USE_DEBUG_LIBRARIES "$<CONFIG:Debug>")

# CMake has no default optimization flags for custom configurations.
foreach(language IN ITEMS C CXX)
    if(NOT CMAKE_${language}_FLAGS_RELEASEMASTERGOLD)
        set(CMAKE_${language}_FLAGS_RELEASEMASTERGOLD "${CMAKE_${language}_FLAGS_RELEASE}")
    endif()
endforeach()

# Clear predefined flags which we going to define ourselves
string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS}) # exceptions
string(REGEX REPLACE "/Z(7|i|I)" "" CMAKE_CXX_FLAGS_DEBUG ${CMAKE_CXX_FLAGS_DEBUG}) # debug information format

# Enable standard C++ exceptions everywhere except ReleaseMasterGold
add_compile_options($<$<NOT:$<CONFIG:ReleaseMasterGold>>:/EHsc>)

# Disable MS STL exceptions on ReleaseMasterGold
add_compile_definitions($<$<CONFIG:ReleaseMasterGold>:_HAS_EXCEPTIONS=0>)

# Enable debug information for all configurations
add_compile_options(/Zi /FS)

if (MSVC_VERSION GREATER_EQUAL 1930)
    add_compile_options(
        "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Release,ReleaseMasterGold>>:/experimental:deterministic>"
        "$<$<AND:$<STREQUAL:$<TARGET_PROPERTY:NAME>,xrCore>,$<CONFIG:Release,ReleaseMasterGold>>:/wd5048>")
    foreach(root IN LISTS xray_source_roots)
        string(REPLACE "/" "\\" source_native "${root}")
        add_compile_options(
            "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Release,ReleaseMasterGold>>:/pathmap:${source_native}=.>"
            "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Release,ReleaseMasterGold>>:/pathmap:${root}=.>")
    endforeach()
endif()

# Enable SSE2 for 32-bit build
# (on x64 it's always enabled and produces error if try to to enable it)
add_compile_options($<$<EQUAL:${CMAKE_SIZEOF_VOID_P},4>:/arch:SSE2>)

# Disable specific warnings
add_compile_options(
    /wd4201 # nonstandard extension used : nameless struct/union
    /wd4251 # class 'x' needs to have dll-interface to be used by clients of class 'y'
    /wd4275 # non dll-interface class 'x' used as base for dll-interface class 'y'
)

# The MSVC linker settings:
add_link_options("/LARGEADDRESSAWARE")
add_link_options("/PDBALTPATH:%_PDB%")

set(XRAY_DISABLE_WARNINGS "/w")
