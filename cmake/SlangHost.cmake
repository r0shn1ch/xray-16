function(xray_configure_slang_host)
    # Slang's bootstrap executable uses wmain on Windows. The other generators use main.
    if (MINGW AND TARGET slang-bootstrap)
        target_link_options(slang-bootstrap PRIVATE -municode)
    endif()
endfunction()

cmake_language(DEFER CALL xray_configure_slang_host)
