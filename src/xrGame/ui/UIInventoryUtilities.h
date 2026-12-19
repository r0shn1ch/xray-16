#pragma once
#include "inventory_item.h"
#include "character_info_defs.h"
#include "xrUICore/ui_defs.h"

class CUIStatic;

//grid size in the texture of the equipment
#define INV_GRID_WIDTH 50.0f
#define INV_GRID_HEIGHT 50.0f

//The size of the grid in the character icon texture
#define ICON_GRID_WIDTH 64.0f
#define ICON_GRID_HEIGHT 64.0f
//Size of character icon for inventor and trade
#define CHAR_ICON_WIDTH 2
#define CHAR_ICON_HEIGHT 2

//The size of the character's full-size icon
#define CHAR_ICON_FULL_WIDTH 2
#define CHAR_ICON_FULL_HEIGHT 5

#define TRADE_ICONS_SCALE (4.f / 5.f)

namespace InventoryUtilities
{
//compares the elements by the space they occupy in the backpack.
//for sorting
bool GreaterRoomInRuck(PIItem item1, PIItem item2);
//to check the free space
bool FreeRoom_inBelt(TIItemContainer& item_list, PIItem item, int width, int height);

// get shader for BuyWeaponWnd
const ui_shader& GetBuyMenuShader();
//receive a shader on the icons of the inventor
const ui_shader& GetEquipmentIconsShader();
// Shader on character icons in multiplayer
const ui_shader& GetMPCharIconsShader();
// get shader for outfit icons in upgrade menu
const ui_shader& GetOutfitUpgradeIconsShader();
// get shader for weapon icons in upgrade menu
const ui_shader& GetWeaponUpgradeIconsShader();
//Remove all sheaders
void DestroyShaders();
void CreateShaders();

// Get the value of time in text form

// Accuracy of the return function of GetGameDateTimeAsString values: up to hours, up to minutes, up to seconds
enum ETimePrecision
{
    etpTimeToHours = 0,
    etpTimeToMinutes,
    etpTimeToSeconds,
    etpTimeToMilisecs,
    etpTimeToSecondsAndDay
};

// Accuracy of the return function of GetGameDateTimeAsString values: up to one year, up to one month, up to the day
enum EDatePrecision
{
    edpDateToDay,
    edpDateToMonth,
    edpDateToYear
};

shared_str GetGameDateAsString(EDatePrecision datePrec, char dateSeparator = ',', bool numericMonth = false);
shared_str GetGameTimeAsString(ETimePrecision timePrec, char timeSeparator = ':', bool full_mode = true);
shared_str GetDateAsString(ALife::_TIME_ID time, EDatePrecision datePrec, char dateSeparator = ',', bool numericMonth = false);
shared_str GetTimeAsString(ALife::_TIME_ID time, ETimePrecision timePrec, char timeSeparator = ':', bool full_mode = true);
shared_str GetTimeAndDateAsString(ALife::_TIME_ID time);
shared_str Get_GameTimeAndDate_AsString();

LPCSTR GetTimePeriodAsString(pstr _buff, u32 buff_sz, ALife::_TIME_ID _from, ALife::_TIME_ID _to);
// Show the weight that bears (pInvOnner)
void UpdateWeight(CUIStatic& wnd, CInventoryOwner* pInvOwner, bool withPrefix = false);
void UpdateWeightStr(CUIStatic& wnd, CUIStatic& wnd_max, CInventoryOwner* pInvOwner);

// The function and relationship of the rank-identifier line
LPCSTR GetRankAsText(CHARACTER_RANK_VALUE rankID);
LPCSTR GetReputationAsText(CHARACTER_REPUTATION_VALUE rankID);
LPCSTR GetGoodwillAsText(CHARACTER_GOODWILL goodwill);

void ClearCharacterInfoStrings();

void SendInfoToActor(LPCSTR info_id);
void SendInfoToLuaScripts(shared_str info);
u32 GetGoodwillColor(CHARACTER_GOODWILL gw);
u32 GetRelationColor(ALife::ERelationType r);
u32 GetReputationColor(CHARACTER_REPUTATION_VALUE rv);
};
