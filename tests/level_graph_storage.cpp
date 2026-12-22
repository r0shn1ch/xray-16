#include "xrAICore/pch.hpp"
#include "xrAICore/Navigation/level_graph.h"

#undef NDEBUG
#include <cassert>
#include <filesystem>
#include <fstream>

namespace
{
template <typename Node>
void check_graph(const std::filesystem::path& path, xrAI_Versions version, pcstr prefix)
{
    hdrNODES header{};
    header.version = version;
    header.count = 2;
    header.size = 1.f;
    header.size_y = 1.f;
    header.aabb.set(Fvector().set(0.f, 0.f, 0.f), Fvector().set(1.f, 1.f, 1.f));
    Node nodes[2]{};
    nodes[0].plane = 15;
    nodes[1].high.cover0 = 7;

    CMemoryWriter writer;
    writer.open_chunk(0);
    const u32 offset = static_cast<u32>(writer.tell());
    writer.w(&header, sizeof(header));
    writer.w(nodes, sizeof(nodes));
    writer.close_chunk();
    writer.open_chunk(1);
    const u32 size = sizeof(header) + sizeof(nodes);
    const xr_string name = xr_string(prefix) + LEVEL_GRAPH_NAME;
    CLocatorAPI::archive_file_header(writer, name.c_str(), size, size, 0, offset);
    writer.close_chunk();
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(writer.pointer()), writer.size());
        assert(output.good());
    }

    auto& archive = FS.m_archives.emplace_back();
    archive.vfs_idx = FS.m_archives.size() - 1;
    archive.path = path.string().c_str();
    FS.LoadArchive(archive, "");
    for (int reload = 0; reload < 3; ++reload)
    {
        CLevelGraph graph(prefix);
        assert(graph.header().version() == version);
        assert(graph.end() - graph.begin() == 2);
        assert(graph.vertex(0u)->plane() == 15);
        assert(graph.vertex(1u)->high_cover(0) == 7);
        const auto* vertices = graph.begin();
        graph.set_mask(0u);
        assert(!graph.is_accessible(0u) && graph.is_accessible(1u));
        graph.reset_access_mask();
        assert(graph.is_accessible(0u) && graph.is_accessible(1u));
        assert(graph.begin() == vertices && graph.vertex(1u)->high_cover(0) == 7);
    }
}
} // namespace

int main()
{
    const auto legacy = std::filesystem::temp_directory_path() / "openxray-graph-legacy.xdb";
    const auto current = std::filesystem::temp_directory_path() / "openxray-graph-current.xdb";
    Core.Initialize("level_graph_storage_test", nullptr, false);
    check_graph<NodeCompressed10>(legacy, XRAI_VERSION_CS_COP, "legacy" DELIMITER);
    check_graph<NodeCompressed>(current, XRAI_CURRENT_VERSION, "current" DELIMITER);
    Core._destroy();
    std::filesystem::remove(legacy);
    std::filesystem::remove(current);
}
