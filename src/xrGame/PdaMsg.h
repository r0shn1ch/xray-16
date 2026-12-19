/////////////////////////////////////////////////////
//
// PdaMsg.h = message sent by PDA
//
/////////////////////////////////////////////////////

#pragma once
#include "alife_space.h"
#include "pda_space.h"

//structure for PDA message description,
//used for the maintenance of lairs
typedef struct tagSPdaMessage
{
    EPdaMsg msg;

    // Rule if we've received a message
    //And false if we sent it.
    bool receive;

    // Rule if message is a question
    //and false if the answer
    bool question;

    // Information
    shared_str info_id;

    //Date of receipt/sent
    ALife::_TIME_ID time;

} SPdaMessage;

//Information on the contacts of characters on PDA and during the dialogue
struct TALK_CONTACT_DATA
{
    TALK_CONTACT_DATA() = default;
    TALK_CONTACT_DATA(u16 contact_id, ALife::_TIME_ID contact_time) : id(contact_id), time(contact_time){};

    // id character you talked to.
    u16 id{ u16(-1) };

    //contact time
    ALife::_TIME_ID time{};
};

using TALK_CONTACT_VECTOR = xr_vector<TALK_CONTACT_DATA>;
