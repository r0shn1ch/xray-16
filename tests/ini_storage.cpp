#include "xrCore/stdafx.h"
#include "xrCore/xr_ini.h"

#undef NDEBUG
#include <cassert>
#include <filesystem>
#include <fstream>

int main()
{
    static_assert(sizeof(CInifile) < sizeof(string_path));
    Core.Initialize("ini_storage_test", nullptr, false);
    {
        char data[] = "[logic]\r\nactive = walker\r\n";
        IReader source(data, sizeof(data) - 1);
        CInifile config(&source);
        assert(config.fname() && !config.fname()[0]);
        assert(xr_strcmp(config.r_string("logic", "active"), "walker") == 0);

        const auto path = std::filesystem::temp_directory_path() / "openxray-ini-storage.ltx";
        assert(config.save_as(path.string().c_str()));
        assert(std::filesystem::equivalent(path, config.fname()));
        assert(config.save_as());
        CInifile named(path.string().c_str(), true, false);
        assert(std::filesystem::equivalent(path, named.fname()));
        std::ifstream saved(path, std::ios::binary);
        assert(saved.is_open());
        xr_vector<char> bytes{ std::istreambuf_iterator<char>(saved), std::istreambuf_iterator<char>() };
        saved.close();
        IReader copy(bytes.data(), bytes.size());
        CInifile restored(&copy);
        assert(restored.line_exist("logic", "active"));
        assert(xr_strcmp(restored.r_string("logic", "active"), "walker") == 0);
        std::filesystem::remove(path);
    }
    Core._destroy();
}
