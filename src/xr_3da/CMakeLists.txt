if (ANDROID AND XRAY_ANDROID_SHARED)
    # Use one lld dependency file. Newer CMake versions otherwise append their own
    # --dependency-file flag, overriding the persistent file used for packaging.
    set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
    add_library(xr_3da SHARED)
else()
    add_executable(xr_3da)
endif()

target_sources(xr_3da PRIVATE
    entry_point.cpp
    stdafx.h

    resource.h
    resource.rc

    splash_oxr.bmp
    stalker_cop.ico
    stalker_cs.ico
    stalker_soc.ico
)

set_property(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    PROPERTY
    VS_STARTUP_PROJECT xr_3da
)

target_include_directories(xr_3da
    PRIVATE
    "${XRAY_SOURCE_DIR}/src"
    "${XRAY_SOURCE_DIR}/sdk/include"
)

target_link_libraries(xr_3da
    PRIVATE
    xrCore
    xrAPI
    xrEngine
    xrRender_GL
    xrRenderVK
    xrGame
    xrMaterialSystem
    xrParticles
)
target_compile_definitions(xr_3da PRIVATE XRAY_HAS_VULKAN_RENDERER)

if (WIN32)
    set_target_properties(xr_3da PROPERTIES WIN32_EXECUTABLE ON)
    target_link_libraries(xr_3da PRIVATE xrRenderPC_R4)

    if (CMAKE_HOST_WIN32)
        set(linked_runtime "$<TARGET_RUNTIME_DLLS:xr_3da>")
        if (CMAKE_SIZEOF_VOID_P EQUAL 8)
            set(runtime_arch x64)
            set(ansel_runtime AnselSDK64.dll)
        else()
            set(runtime_arch x86)
            set(ansel_runtime AnselSDK32.dll)
        endif()
        set(sdk_runtime_dir "${XRAY_SOURCE_DIR}/sdk/binaries/${runtime_arch}")
        string(APPEND linked_runtime ";${sdk_runtime_dir}/${ansel_runtime};${sdk_runtime_dir}/discord_game_sdk.dll")
        get_filename_component(vulkan_lib_dir "${Vulkan_LIBRARY}" DIRECTORY)
        if (vulkan_lib_dir AND EXISTS "${vulkan_lib_dir}/../bin/vulkan-1.dll")
            string(APPEND linked_runtime ";${vulkan_lib_dir}/../bin/vulkan-1.dll")
        endif()
        if (MSVC)
            get_filename_component(linker_directory "${CMAKE_LINKER}" DIRECTORY)
            find_program(xray_dumpbin NAMES dumpbin HINTS "${linker_directory}")
            set(runtime_tool dumpbin)
            set(runtime_command "${xray_dumpbin}")
            # DirectXTex also imports the MSVC OpenMP runtime.
            set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
            set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)
            include(InstallRequiredSystemLibraries)
            if (CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
                string(APPEND linked_runtime ";${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}")
            endif()
        else()
            set(runtime_tool objdump)
            set(runtime_command "${CMAKE_OBJDUMP}")
        endif()

        if (runtime_command)
            set(runtime_directories "")
            foreach (dependency SDL2::SDL2 OpenAL::OpenAL Ogg::Ogg Vorbis::Vorbis
                                Vorbis::VorbisFile Theora::Theora JPEG::JPEG LZO::LZO)
                if (TARGET ${dependency})
                    list(APPEND runtime_directories "$<TARGET_FILE_DIR:${dependency}>"
                        "$<TARGET_FILE_DIR:${dependency}>/../bin")
                endif()
            endforeach()
            list(REMOVE_DUPLICATES runtime_directories)
            set_property(TARGET xr_3da APPEND PROPERTY LINK_DEPENDS "${XRAY_SOURCE_DIR}/cmake/StageWindowsRuntime.cmake")
            add_custom_command(TARGET xr_3da POST_BUILD
                COMMAND "${CMAKE_COMMAND}"
                    "-Dexecutable=$<TARGET_FILE:xr_3da>"
                    "-Dlinked_runtime=${linked_runtime}"
                    "-Ddependency_directories=${runtime_directories}"
                    "-Ddependency_tool=${runtime_tool}"
                    "-Ddependency_command=${runtime_command}"
                    -P "${XRAY_SOURCE_DIR}/cmake/StageWindowsRuntime.cmake"
                VERBATIM
            )
        endif()
    endif()
endif()

if (ANDROID AND XRAY_ANDROID_SHARED)
    # SDLActivity loads libmain.so and resolves the C-linkage SDL_main symbol.
    target_compile_definitions(xr_3da PRIVATE XRAY_ANDROID_SHARED)
endif()

set_target_properties(xr_3da PROPERTIES
    PREFIX ""
)

if (ANDROID AND XRAY_ANDROID_SHARED)
    set_target_properties(xr_3da PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME main
    )
    # Capture the actual static archives and shared libraries opened by lld.
    target_link_options(xr_3da PRIVATE "LINKER:--dependency-file=$<TARGET_FILE:xr_3da>.link.d")
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_custom_command(TARGET xr_3da POST_BUILD
        COMMAND "${Python3_EXECUTABLE}" "${XRAY_SOURCE_DIR}/android/apk/native_link.py" "$<TARGET_FILE:xr_3da>"
        VERBATIM
    )
    if (CMAKE_HOST_WIN32)
        # Keep Ninja's final freshness check stable when the Windows-hosted
        # Android linker leaves libmain.so timestamped just before a linked
        # static archive.
        add_custom_command(TARGET xr_3da POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E touch "$<TARGET_FILE:xr_3da>"
            VERBATIM
        )
    endif()
endif()

install(TARGETS xr_3da
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
