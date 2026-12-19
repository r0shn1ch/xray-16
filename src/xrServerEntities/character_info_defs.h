#pragma once

#include "alife_space.h"
#include "xrCore/xrstring.h"

//personal relationship (advantage) of one character to another -
//value from -100< (very hostile) to >100 (very tremory)
typedef int CHARACTER_GOODWILL;
#define NO_GOODWILL -type_max<CHARACTER_GOODWILL>
#define NEUTRAL_GOODWILL CHARACTER_GOODWILL(0)

typedef shared_str CHARACTER_CLASS;
#define NO_CHARACTER_CLASS nullptr

//character's reputation is the value of -100 (very bad, limitless)
//Up to 100 (very good, noble)
typedef int CHARACTER_REPUTATION_VALUE;
#define NO_REPUTATION -type_max<CHARACTER_REPUTATION_VALUE>
#define NEUTAL_REPUTATION 0

//character rank - value from 0 (very untested)
//up to >100 (very experienced)
typedef int CHARACTER_RANK_VALUE;
#define NO_RANK -type_max<CHARACTER_RANK_VALUE>

typedef shared_str CHARACTER_COMMUNITY_ID;
#define NO_COMMUNITY_ID CHARACTER_COMMUNITY_ID(NULL)

typedef int CHARACTER_COMMUNITY_INDEX;
#define NO_COMMUNITY_INDEX CHARACTER_COMMUNITY_INDEX(-1)
