///////////////////////////////////////////////////////////////
// game_news.cpp
// News register: simulation news + story stories
///////////////////////////////////////////////////////////////

#include "StdAfx.h"
#include "game_news.h"
#include "game_news_serialization.h"
#include "Common/object_broker.h"

// #include "date_time.h"

void GAME_NEWS_DATA::save(IWriter& stream)
{
    save_data(m_type, stream);
    save_data(news_caption, stream);
    save_data(news_text, stream);
    save_data(receive_time, stream);
    save_data(texture_name, stream);
    stream.w_stringZ(game_news_serialization::TextureRectMarker);
    save_data(tex_rect, stream);
}

void GAME_NEWS_DATA::load(IReader& stream)
{
    load_data(m_type, stream);
    load_data(news_caption, stream);
    load_data(news_text, stream);
    load_data(receive_time, stream);
    load_data(texture_name, stream);
    game_news_serialization::read_texture_rect(stream, tex_rect);
}

/*
LPCSTR GAME_NEWS_DATA::SingleLineText()
{
    if( xr_strlen(full_news_text.c_str()) )
        return full_news_text.c_str();
    string128	time = "";

    // Calc current time
    u32 years, months, days, hours, minutes, seconds, milliseconds;
    split_time		(receive_time, years, months, days, hours, minutes, seconds, milliseconds);
//#pragma todo("Satan->Satan : insert carry-over")
    //xr_sprintf(time, "%02i:%02i \\n", hours, minutes);
    xr_sprintf		(time, "%02i:%02i, ", hours, minutes);
//	strconcat	(result, locationName, time, newsPhrase);

    full_news_text			= time;
//	full_news_text			+= "%c[255,189,189,224] ";
    full_news_text			+= news_caption.c_str();
    full_news_text			+= " ";
//	full_news_text			+= " %c[default]";
    full_news_text			+= news_text.c_str();

    return full_news_text.c_str();
}
*/
