#include "utils.h"
#include <codecvt>
#include <locale>
#include <string>
#include <vector>

std::string WCharToUTF8(const std::wstring& text)
{
    return std::wstring_convert<std::codecvt_utf8<wchar_t>>{}.to_bytes(text);
}

std::wstring UTF8ToWChar(const std::string& text)
{
    return std::wstring_convert<std::codecvt_utf8<wchar_t>>{}.from_bytes(text);
}

int wmain(int argc, wchar_t** argv);

int main(int argc, char** argv)
{
    std::vector<std::wstring> values(argc);
    std::vector<wchar_t*> arguments(argc + 1);
    for (int i = 0; i < argc; ++i)
    {
        values[i] = UTF8ToWChar(argv[i]);
        arguments[i] = values[i].data();
    }
    return wmain(argc, arguments.data());
}
