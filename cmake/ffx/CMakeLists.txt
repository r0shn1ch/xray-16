cmake_minimum_required(VERSION 3.23)
project(FidelityFX_SC LANGUAGES C CXX)

find_package(Threads REQUIRED)
set(src "${FFX_SOURCE}/src")
set(libs "${FFX_SOURCE}/libs")
set(out "${CMAKE_CURRENT_BINARY_DIR}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}/ffx_sc.cpp" "${src}/glsl_compiler.cpp" "${src}/pch.hpp" "${src}/utils.h")

function(replace_block start end replacement)
    string(FIND "${code}" "${start}" first)
    string(FIND "${code}" "${end}" last)
    if(first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Unexpected FidelityFX_SC source near ${start}")
    endif()
    string(SUBSTRING "${code}" 0 ${first} before)
    string(SUBSTRING "${code}" ${last} -1 after)
    set(code "${before}${replacement}\n\n${after}" PARENT_SCOPE)
endfunction()

file(READ "${src}/ffx_sc.cpp" code)
string(REPLACE "#include \"hlsl_compiler.h\"" "" code "${code}")
string(REPLACE "#include <Windows.h>" "" code "${code}")
string(REPLACE "#include <pathcch.h>" "" code "${code}")
replace_block("    std::replace(inoutOutputPath" "void LaunchParameters::ParsePermutationOption" [=[
    auto dir = fs::absolute(WCharToUTF8(inoutOutputPath)).lexically_normal();
    fs::create_directories(dir);
    inoutOutputPath = UTF8ToWChar(dir.string());
}]=])
replace_block("    PWSTR canonicalFileNameRaw" "void Application::GenerateMacroPermutations" [=[
    return UTF8ToWChar((fs::path(WCharToUTF8(outputPath)) / WCharToUTF8(fileName)).string());
}]=])
replace_block("    if (m_Params.compiler.empty())" "    std::vector<fs::path> includeSearchPaths" [=[
    if (m_Params.compiler != L"glslang")
        throw std::runtime_error("Expected GLSL");
    m_Compiler = std::make_unique<GLSLCompiler>(glslangExe, shaderPath, shaderName, shaderFileName, outputPath,
                                                m_Params.disableLogs, m_Params.debugCompile);]=])
string(REGEX REPLACE "_wfopen_s\\(&fp, ([A-Za-z]+)\\.c_str\\(\\), L\"wb\"\\);" "fp = fopen(WCharToUTF8(\\1).c_str(), \"wb\");" code "${code}")
string(REPLACE "Predicted %llu" "Predicted %zu" code "${code}")
file(CONFIGURE OUTPUT "${out}/ffx_sc.cpp" CONTENT "@code@" @ONLY)

file(READ "${src}/pch.hpp" code)
string(REGEX REPLACE "#include <(Windows|atlcomcli|dxcapi|d3dcompiler|d3d12shader)\\.h>" "" code "${code}")
string(APPEND code "\n#include <cstring>\n#include <atomic>\n#include <memory>\n#include <cmath>\n")
file(CONFIGURE OUTPUT "${out}/pch.hpp" CONTENT "@code@" @ONLY)
configure_file("${src}/compiler.h" "${out}/compiler.h" COPYONLY)
configure_file("${src}/glsl_compiler.h" "${out}/glsl_compiler.h" COPYONLY)
file(READ "${src}/utils.h" code)
string(REPLACE "#include \"DXBCChecksum.h\"" "" code "${code}")
file(CONFIGURE OUTPUT "${out}/utils.h" CONTENT "@code@" @ONLY)
file(READ "${src}/glsl_compiler.cpp" code)
string(REPLACE "glslangValidator.exe" "glslangValidator" code "${code}")
string(REPLACE "snprintf(out_ptr, 32," "snprintf(out_ptr, 3," code "${code}")
string(REPLACE "if (token != \"\\r\")" "if (!token.empty() && token != \"\\r\")" code "${code}")
string(REPLACE "token.pop_back();" "if (token.back() == '\\r') token.pop_back();" code "${code}")
string(REPLACE "m_GlslangExe + \" \"" "\"\\\"\" + m_GlslangExe + \"\\\" \"" code "${code}")
string(REPLACE "%s[%lu]" "%s[%u]" code "${code}")
file(CONFIGURE OUTPUT "${out}/glsl_compiler.cpp" CONTENT "@code@" @ONLY)

add_executable(FidelityFX_SC main.cpp "${out}/ffx_sc.cpp" "${out}/glsl_compiler.cpp"
    "${libs}/MD5/md5.cpp" "${libs}/SPIRV-Reflect/spirv_reflect.c"
    "${libs}/tiny-process-library/process.cpp" "${libs}/tiny-process-library/process_unix.cpp")
target_compile_features(FidelityFX_SC PRIVATE cxx_std_17)
target_include_directories(FidelityFX_SC PRIVATE "${out}" "${libs}/MD5" "${libs}/SPIRV-Reflect" "${libs}/tiny-process-library")
target_link_libraries(FidelityFX_SC PRIVATE Threads::Threads)
