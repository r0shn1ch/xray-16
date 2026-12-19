cmake_minimum_required(VERSION 3.23)

find_package(Git REQUIRED)
file(MAKE_DIRECTORY "${destination}")

function(fetch_git)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -c "safe.directory=${destination}" -C "${destination}" ${ARGN}
        COMMAND_ERROR_IS_FATAL ANY)
endfunction()

fetch_git(init --quiet)
fetch_git(config remote.origin.url "${repository}")
fetch_git(config remote.origin.promisor true)
fetch_git(config remote.origin.partialclonefilter blob:none)
if(DEFINED patterns)
    string(REPLACE "," ";" entries "${patterns}")
    fetch_git(sparse-checkout set --no-cone -- ${entries})
else()
    string(REPLACE "," ";" directories "${tree}")
    fetch_git(sparse-checkout set --cone -- ${directories})
endif()
fetch_git(fetch --no-tags --depth=1 --filter=blob:none origin "${revision}")
fetch_git(checkout --detach "${revision}")
