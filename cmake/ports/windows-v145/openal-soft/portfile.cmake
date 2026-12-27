# MSVC 14.52 makes unique_ptr::operator* a template. OpenAL Soft 1.25.2 takes its address.
vcpkg_check_linkage(ONLY_DYNAMIC_LIBRARY)
vcpkg_download_distfile(archive
    URLS "https://github.com/kcat/openal-soft/releases/download/${VERSION}/openal-soft-${VERSION}-bin.zip"
    FILENAME "openal-soft-${VERSION}-bin.zip"
    SHA512 03d90aab890059996b3bdc0de1be8dd31a3486254ec166ab72c9628b6f8e708cb99091c38875a23507e3f754ba4d53073bbbe0101415cefb4bf3fe51f730c2fe
)
vcpkg_extract_source_archive(source ARCHIVE "${archive}")
file(INSTALL "${source}/include/AL" DESTINATION "${CURRENT_PACKAGES_DIR}/include")
file(INSTALL "${source}/libs/Win64/OpenAL32.lib" DESTINATION "${CURRENT_PACKAGES_DIR}/lib")
file(INSTALL "${source}/bin/Win64/soft_oal.dll" DESTINATION "${CURRENT_PACKAGES_DIR}/bin" RENAME OpenAL32.dll)
vcpkg_install_copyright(FILE_LIST "${source}/COPYING" "${source}/LICENSE-pffft")

# Upstream's Win64 DLL uses the system msvcrt.dll via MinGW.
set(VCPKG_POLICY_ALLOW_OBSOLETE_MSVCRT enabled)
