#include "xrCore/stdafx.h"
#include "xrCore/stream_reader.h"

#undef NDEBUG
#include <cassert>
#include <filesystem>
#include <fstream>

namespace
{
void write_archive(const std::filesystem::path& path, u32 page)
{
    CMemoryWriter writer;
    writer.open_chunk(1);
    CLocatorAPI::archive_file_header(writer, "entry", 2 * page, 2 * page, 0, page - 1);
    CLocatorAPI::archive_file_header(writer, "empty", 0, 0, 0, 3 * page - 1);
    CLocatorAPI::archive_file_header(writer, "truncated", 2, 2, 0, 3 * page - 2);
    writer.close_chunk();

    xr_vector<u8> bytes(2 * page, 0);
    writer.w(bytes.data(), page - 1 - writer.tell());
    std::memcpy(bytes.data() + page - 2, "zone", 5);
    bytes.front() = 0x13;
    bytes.back() = 0x37;
    writer.w(bytes.data(), bytes.size());

    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(writer.pointer()), writer.size());
    assert(output.good());
}

#if defined(__linux__)
bool is_mapped(const std::filesystem::path& path)
{
    std::ifstream maps("/proc/self/maps");
    assert(maps.is_open());
    std::string line;
    while (std::getline(maps, line))
        if (line.find(path.string()) != std::string::npos)
            return true;
    return false;
}
#endif

void check_readers(const std::filesystem::path& path)
{
    const u32 page = FS.dwAllocGranularity;
    write_archive(path, page);
    auto& archive = FS.m_archives.emplace_back();
    archive.vfs_idx = FS.m_archives.size() - 1;
    archive.path = path.string().c_str();
    FS.LoadArchive(archive, "");

    auto* reader = FS.r_open("entry");
    assert(reader && reader->length() == 2 * page);
    assert(reader->r_u8() == 0x13);
    reader->seek(2 * page - 1);
    assert(reader->r_u8() == 0x37 && reader->eof());
#if defined(__linux__)
    assert(is_mapped(path));
#endif
    FS.r_close(reader);
#if defined(__linux__)
    assert(!is_mapped(path));
#endif

    auto* stream = FS.rs_open(nullptr, "entry");
    assert(stream && stream->length() == 2 * page);
    xr_vector<u8> bytes(2 * page);
    stream->r(bytes.data(), bytes.size());
    assert(stream->eof() && bytes.front() == 0x13 && bytes.back() == 0x37);
    stream->seek(0);
    assert(stream->r_u8() == 0x13);
    CStreamReader windowed;
    windowed.construct(stream->file_mapping_handle(), page - 1, bytes.size(), archive.size, page);
    windowed.seek(windowed.length());
    assert(windowed.eof());
    windowed.seek(0);
    windowed.advance(page - 2);
    shared_str name;
    windowed.r_stringZ(name);
    assert(name == "zone" && windowed.tell() == page + 3);
    windowed.seek(0);
    windowed.r(bytes.data(), bytes.size());
    assert(windowed.eof() && bytes.front() == 0x13 && bytes.back() == 0x37);
    windowed.destroy();
    FS.r_close(stream);
#if defined(__linux__)
    assert(!is_mapped(path));
#endif
    reader = FS.r_open("empty");
    assert(reader && reader->eof());
    FS.r_close(reader);
    assert(!FS.r_open("truncated"));
    assert(!FS.rs_open(nullptr, "truncated"));
}
} // namespace

int main()
{
    const auto path = std::filesystem::temp_directory_path() / "openxray-archive-readers.xdb";
    Core.Initialize("archive_readers_test", nullptr, false);
    check_readers(path);
    Core._destroy();
    std::filesystem::remove(path);
}
