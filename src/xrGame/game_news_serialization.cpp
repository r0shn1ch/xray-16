#include "xrCore/stdafx.h"
#include "game_news_serialization.h"

#include "Common/object_broker.h"

#include <cstring>

bool game_news_serialization::read_texture_rect(IReader& stream, Frect& rect)
{
    constexpr size_t SerializedBlockSize = sizeof(TextureRectMarker) + sizeof(Frect);
    rect = {};

    if (stream.elapsed() < static_cast<intptr_t>(SerializedBlockSize))
        return false;

    if (std::memcmp(stream.pointer(), TextureRectMarker, sizeof(TextureRectMarker)) != 0)
        return false;

    stream.advance(sizeof(TextureRectMarker));
    load_data(rect, stream);
    return true;
}
