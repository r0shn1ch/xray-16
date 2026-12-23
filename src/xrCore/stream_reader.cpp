#include "stdafx.h"
#include "stream_reader.h"
#include "xrCore/_std_extensions.h"

#if defined(XR_PLATFORM_POSIX)
#include <sys/mman.h>
#endif

#if defined(XR_PLATFORM_WINDOWS)
void CStreamReader::construct(const HANDLE& file_mapping_handle, const size_t& start_offset, const size_t& file_size,
    const size_t& archive_size, const size_t& window_size)
{
    m_file_mapping_handle = file_mapping_handle;
    m_start_offset = start_offset;
    m_file_size = file_size;
    m_archive_size = archive_size;
    m_window_size = std::max(window_size, static_cast<size_t>(FS.dwAllocGranularity));

    map(0);
}
#elif defined(XR_PLATFORM_POSIX)
void CStreamReader::construct(int file_mapping_handle, const size_t& start_offset, const size_t& file_size,
    const size_t& archive_size, const size_t& window_size)
{
    m_file_mapping_handle = file_mapping_handle;
    m_start_offset = start_offset;
    m_file_size = file_size;
    m_archive_size = archive_size;
    m_window_size = std::max(window_size, static_cast<size_t>(FS.dwAllocGranularity));

    map(0);
}
#else
#   error Select or add implementation for your platform
#endif

void CStreamReader::destroy() { unmap(); }
void CStreamReader::map(const size_t& new_offset)
{
    R_ASSERT(m_file_size && new_offset <= m_file_size);
    R_ASSERT(m_start_offset <= m_archive_size && m_file_size <= m_archive_size - m_start_offset);
    // Keep a valid view when seeking directly to EOF.
    m_current_offset_from_start = std::min(new_offset, m_file_size - 1);
    const size_t position = m_start_offset + m_current_offset_from_start;
    const size_t prefix = position % FS.dwAllocGranularity;
    const size_t start_offset = position - prefix;
    m_current_window_size = std::min(m_window_size, m_file_size - m_current_offset_from_start);
    const size_t mapping_size = prefix + m_current_window_size;
#if defined(XR_PLATFORM_WINDOWS)
    m_current_map_view_of_file =
        static_cast<u8*>(MapViewOfFile(m_file_mapping_handle, FILE_MAP_READ, 0, start_offset, mapping_size));
    R_ASSERT2(m_current_map_view_of_file, "Cannot map archive stream window");
#elif defined(XR_PLATFORM_POSIX)
    m_current_map_view_of_file =
        static_cast<u8*>(::mmap(nullptr, mapping_size, PROT_READ, MAP_SHARED, m_file_mapping_handle, start_offset));
    R_ASSERT2(m_current_map_view_of_file != MAP_FAILED, "Cannot map archive stream window");
#else
#   error Select or add implementation for your platform
#endif
    m_start_pointer = m_current_map_view_of_file + prefix;
    m_current_pointer = m_start_pointer + (new_offset - m_current_offset_from_start);
}

void CStreamReader::advance(const int& offset)
{
    const size_t position = tell() + offset;
    R_ASSERT(position <= m_file_size);
    const size_t end = m_current_offset_from_start + m_current_window_size;
    if (position < m_current_offset_from_start || position > end || (position == end && position != m_file_size))
        remap(position);
    else
        m_current_pointer = m_start_pointer + (position - m_current_offset_from_start);
}

void CStreamReader::r(void* buffer, size_t size)
{
    R_ASSERT(size <= m_file_size - tell());
    auto* out = static_cast<u8*>(buffer);
    while (size)
    {
        const size_t available = m_current_window_size - (m_current_pointer - m_start_pointer);
        const size_t count = std::min(size, available);
        std::memcpy(out, m_current_pointer, count);
        out += count;
        size -= count;
        advance(static_cast<int>(count));
    }
}

CStreamReader* CStreamReader::open_chunk(const size_t& chunk_id)
{
    bool compressed;
    const auto size = find_chunk(chunk_id, &compressed);
    if (!size)
        return nullptr;

    R_ASSERT2(!compressed, "cannot use CStreamReader on compressed chunks");
    CStreamReader* result = xr_new<CStreamReader>();
    result->construct(file_mapping_handle(), m_start_offset + tell(), size, m_archive_size, m_window_size);
    return (result);
}

#include "FS_impl.h"
u32 CStreamReader::find_chunk(u32 ID, bool* bCompressed) { return inherited::find_chunk(ID, bCompressed); }
void CStreamReader::r_stringZ(shared_str& dest)
{
    xr_string value;
    while (!eof())
    {
        const size_t available = m_current_window_size - (m_current_pointer - m_start_pointer);
        const auto* end = static_cast<const u8*>(std::memchr(m_current_pointer, 0, available));
        const auto* first = reinterpret_cast<const char*>(m_current_pointer);
        if (end)
        {
            const size_t length = end - m_current_pointer;
            if (value.empty())
                dest = first;
            else
            {
                R_ASSERT(value.size() + length < sizeof(string4096));
                value.append(first, length);
                dest = value.c_str();
            }
            advance(static_cast<int>(length + 1));
            return;
        }
        // Copy the suffix before advance unmaps its window.
        R_ASSERT(value.size() + available < sizeof(string4096));
        value.append(first, available);
        advance(static_cast<int>(available));
    }
    R_ASSERT2(false, "Unterminated archive string");
}
