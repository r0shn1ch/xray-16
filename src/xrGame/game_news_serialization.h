#pragma once

#include "xrCore/_rect.h"

class IReader;

namespace game_news_serialization
{
inline constexpr char TextureRectMarker[] = "$TEXTURE_RECT$";
bool read_texture_rect(IReader& stream, Frect& rect);
} // namespace game_news_serialization
