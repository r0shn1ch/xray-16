#include "pch.hpp"
#include "UIOptionsManager.h"
#include "UIOptionsItem.h"
#include "xrEngine/XR_IOConsole.h"
#include "xrEngine/xr_ioc_cmd.h"

CUIOptionsManager::CUIOptionsManager() : m_restart_flags(0) {}
void CUIOptionsManager::RegisterItem(CUIOptionsItem* item, const shared_str& group)
{
    groups_it it = m_groups.find(group);

    if (m_groups.end() != it)
    {
        (*it).second.push_back(item);
    }
    else
    {
        group_name gr_name = group;
        items_list list;

        list.push_back(item);
        m_groups.insert(std::make_pair(gr_name, list));
    }
}

void CUIOptionsManager::UnRegisterItem(CUIOptionsItem* item)
{
    groups_it it;
    for (it = m_groups.begin(); it != m_groups.end(); ++it)
    {
        for (u32 i = 0; i < (*it).second.size(); i++)
            if ((*it).second[i] == item)
            {
                (*it).second.erase((*it).second.begin() + i);
                return;
            }
    }
}

void CUIOptionsManager::SendMessage2Group(const shared_str& group, const char* message)
{
    groups_it it = m_groups.find(group);

    R_ASSERT2(m_groups.end() != it, "invalid group name");

    for (u32 i = 0; i < (*it).second.size(); i++)
        (*it).second[i]->OnMessage(message);
}

void CUIOptionsManager::SaveBackupValues(const shared_str& group)
{
    groups_it it = m_groups.find(group);

    R_ASSERT3(m_groups.end() != it, "invalid group name", group.c_str());

    for (u32 i = 0; i < (*it).second.size(); i++)
    {
        (*it).second[i]->SaveBackUpOptValue();
    }
}

void CUIOptionsManager::SetCurrentValues(const shared_str& group)
{
    groups_it it = m_groups.find(group);

    R_ASSERT3(m_groups.end() != it, "invalid group name", group.c_str());

    for (auto* item : it->second)
    {
        item->m_presetValue = nullptr;
        item->SetCurrentOptValue();
    }
}

bool CUIOptionsManager::PreviewPreset(pcstr command, u32 preset)
{
    const auto* source = dynamic_cast<CCC_RenderPreset*>(Console->GetCommand(command));
    if (!source)
        return false;

    const auto values = source->GetValues(preset);
    if (values.empty())
        return false;

    // A renderer preset can affect both the basic and advanced tabs.
    // Preview only the named settings and leave the running renderer alone.
    for (const auto& group : m_groups)
    {
        for (auto* item : group.second)
        {
            if (!item->m_entry)
                continue;
            const auto value = values.find(item->m_entry.c_str());
            if (value != values.end())
            {
                item->m_presetValue = value->second.c_str();
                item->SetCurrentOptValue();
            }
        }
    }
    return true;
}

void CUIOptionsManager::SaveValues(const shared_str& group)
{
    groups_it it = m_groups.find(group);

    R_ASSERT3(m_groups.end() != it, "invalid group name", group.c_str());

    for (u32 i = 0; i < (*it).second.size(); i++)
    {
        CUIOptionsItem* oi = (*it).second[i];
        // Applying a preset also changes controls returned to their backup
        // value by hand. Keep that explicit selection over the preset.
        if (oi->m_presetValue || oi->IsChangedOptValue())
            oi->SaveOptValue();
        oi->m_presetValue = nullptr;
    }
}

void CUIOptionsManager::UndoGroup(const shared_str& group)
{
    groups_it it = m_groups.find(group);
    R_ASSERT2(m_groups.end() != it, "invalid group name");

    for (u32 i = 0; i < (*it).second.size(); i++)
    {
        CUIOptionsItem* oi = (*it).second[i];
        oi->m_presetValue = nullptr;
        if (oi->IsChangedOptValue())
            oi->UndoOptValue();
    }
}

void CUIOptionsManager::OptionsPostAccept()
{
    if (m_restart_flags & e_vid_restart)
        Console->Execute("vid_restart");

    if (m_restart_flags & e_snd_restart)
        Console->Execute("snd_restart");

    if (m_restart_flags & e_ui_restart)
        Console->Execute("ui_restart");

    m_restart_flags &= ~e_vid_restart;
    m_restart_flags &= ~e_snd_restart;
    m_restart_flags &= ~e_ui_restart;
}

void CUIOptionsManager::DoVidRestart() { m_restart_flags |= e_vid_restart; }
void CUIOptionsManager::DoSndRestart() { m_restart_flags |= e_snd_restart; }
void CUIOptionsManager::DoUIRestart() { m_restart_flags |= e_ui_restart; }
void CUIOptionsManager::DoSystemRestart() { m_restart_flags |= e_system_restart; }
