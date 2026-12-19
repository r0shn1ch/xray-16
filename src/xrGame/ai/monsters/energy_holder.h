#pragma once

class CEnergyHolder
{
    // Energy
    float m_value; // Current value of energy
    float m_restore_vel; // Recovery rate (ltx-param)
    float m_decline_vel; // Speed of energy reduction in active state (ltx-param)
    float m_critical_value; // Critical value of energy less than the activity will be disabled (ltx-param)
    float m_activate_value; // value of energy greater than the activity can be restored (ltx-param)
    u32 m_time_last_update; // the last energy renewal
    float m_aggressive_restore_vel; // Aggressive recovery rate (ltx-param)

    // Activity
    bool m_active;

    // Automatic activation/deactivation
    bool m_auto_activate;
    bool m_auto_deactivate;

    // updated energy permitted
    bool m_enable;

    // Aggressive state
    bool m_aggressive;

public:
    CEnergyHolder();
    virtual ~CEnergyHolder();

    virtual void reinit();
    virtual void reload(LPCSTR section, LPCSTR prefix = "", LPCSTR suffix = "");

    virtual void schedule_update();

    virtual void on_activate(){};
    virtual void on_deactivate(){};

    // Field activity
    void activate();
    void deactivate();
    IC bool is_active() { return m_active; }
    IC bool can_activate() { return (m_value > m_activate_value); }
    IC bool should_deactivate() { return (m_value < m_critical_value); }
    IC void set_auto_activate(bool b_auto = true) { m_auto_activate = b_auto; }
    IC void set_auto_deactivate(bool b_auto = true) { m_auto_deactivate = b_auto; }
    void enable();
    IC void disable() { m_enable = false; }
    IC void set_aggressive(bool b_val = true) { m_aggressive = b_val; }
    // DEBUG
    IC float get_value() { return m_value; }
};
