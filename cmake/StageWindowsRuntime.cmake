cmake_minimum_required(VERSION 3.23)

if (POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()

set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM windows+pe)
set(CMAKE_GET_RUNTIME_DEPENDENCIES_TOOL "${dependency_tool}")
set(CMAKE_GET_RUNTIME_DEPENDENCIES_COMMAND "${dependency_command}")

get_filename_component(output_directory "${executable}" DIRECTORY)

function(stage_runtime_file dependency)
    get_filename_component(name "${dependency}" NAME)
    file(REAL_PATH "${dependency}" source)
    set(destination "${output_directory}/${name}")
    if (EXISTS "${destination}")
        file(REAL_PATH "${destination}" destination)
    endif()
    if (NOT source STREQUAL destination)
        file(COPY_FILE "${source}" "${destination}" ONLY_IF_DIFFERENT)
    endif()
endfunction()

# Stage the declared package DLLs before scanning for their dependencies.
foreach (dependency IN LISTS linked_runtime)
    stage_runtime_file("${dependency}")
    get_filename_component(name "${dependency}" NAME)
    list(APPEND runtime_files "${name}")
    string(TOLOWER "${name}" name)
    list(APPEND linked_runtime_names "${name}")
endforeach()

list(REMOVE_DUPLICATES dependency_directories)
file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${executable}"
    DIRECTORIES ${dependency_directories}
    RESOLVED_DEPENDENCIES_VAR resolved
    UNRESOLVED_DEPENDENCIES_VAR unresolved
    PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-"
    POST_EXCLUDE_REGEXES "[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\]" "[/\\\\][Ss][Yy][Ss][Ww][Oo][Ww]64[/\\\\]"
)

foreach (dependency IN LISTS unresolved)
    message(WARNING "Windows runtime dependency ${dependency} was not found for ${executable}")
endforeach()

# Package exports marked UNKNOWN IMPORTED may only expose an import library.
# Check the discovered package directories for the DLLs named by the PE imports.
foreach (dependency IN LISTS resolved)
    get_filename_component(name "${dependency}" NAME)
    string(TOLOWER "${name}" name_key)
    if (name_key IN_LIST linked_runtime_names)
        continue()
    endif()
    foreach (directory IN LISTS dependency_directories)
        if (EXISTS "${directory}/${name}")
            set(dependency "${directory}/${name}")
            break()
        endif()
    endforeach()
    stage_runtime_file("${dependency}")
    list(APPEND runtime_files "${name}")
endforeach()

list(REMOVE_DUPLICATES runtime_files)
list(JOIN runtime_files "\n" runtime_list)
file(WRITE "${output_directory}/xr_3da.runtime" "${runtime_list}\n")
