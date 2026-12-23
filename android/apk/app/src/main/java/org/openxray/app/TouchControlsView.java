package org.openxray.app;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.SystemClock;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;

/**
 * Resource-independent Android input overlay.
 *
 * The view never edits or depends on game UI assets. It translates touches
 * into engine actions and relative mouse input, so original PC resources and
 * modded menus remain usable without Android-specific copies.
 */
final class TouchControlsView extends View {
    static final int CONTROL_FORWARD = 0;
    static final int CONTROL_BACK = 1;
    static final int CONTROL_LEFT = 2;
    static final int CONTROL_RIGHT = 3;
    static final int CONTROL_INVENTORY = 4;
    static final int CONTROL_FIRE = 6;
    private static final int CONTROL_USE = 5;
    private static final int CONTROL_AIM = 9;
    private static final int CONTROL_CROUCH = 12;
    private static final int CONTROL_MAP = 25;
    private static final int CONTROL_ESCAPE = 7;
    static final int CONTROL_SPRINT = 13;

    private static final int NO_POINTER = -1;

    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density;
    private final TouchInput input = new TouchInput();
    private final int lookSensitivity, aimSensitivity;

    // Indices 0..3 are the directions of the same stick. Other indices match TouchUpdate.
    static final int STICK = CONTROL_RIGHT;
    private static final float[][] DEFAULTS = {
        {}, {}, {}, {15, 73, 15}, {27, 10, 7}, {76, 61, 7}, {14, 29, 10},
        {19, 10, 5}, {35, 10, 5}, {89, 49, 9}, {72, 79, 6}, {94, 74, 6},
        {81, 76, 6}, {15, 47, 6}, {42, 10, 5}, {31, 91, 5}, {38, 91, 6},
        {45, 91, 6}, {52, 91, 6}, {59, 91, 5}, {66, 91, 5}, {70, 10, 5},
        {77, 10, 5}, {84, 10, 5}, {91, 10, 5}, {49, 10, 5}, {56, 10, 5},
        {63, 74, 5}, {57, 74, 5}, {71, 37, 5}, {79, 37, 5}, {5, 39, 5}, {24, 47, 6}
    };
    private static final int COUNT = DEFAULTS.length;
    static final int COLLAPSE = COUNT - 2;
    private static final int MORE = COUNT - 1;
    private boolean expanded;
    private final boolean[] primary = new boolean[COUNT];
    private boolean collapsed;
    boolean allowAutoRun;
    private final int[] pointers = new int[COUNT];
    private final float[][] layout = new float[COUNT][4];
    private final String[] labels;
    private final String autoRunLabel;
    private final android.content.SharedPreferences prefs;
    private int mousePointer = NO_POINTER;
    private float joystickX, joystickY, mouseX, mouseY, mouseDownX, mouseDownY, aimX, aimY;
    private final int touchSlop;
    private boolean tapCandidate;
    private long mouseDownTime;
    private int activeMask;
    int selected = CONTROL_FIRE;
    Runnable onSelection;
    private float dragX, dragY;

    TouchControlsView(Context context) {
        super(context);
        touchSlop = ViewConfiguration.get(context).getScaledTouchSlop();
        density = getResources().getDisplayMetrics().density;
        Context localized = LauncherActivity.localizedContext(context);
        labels = localized.getResources().getStringArray(R.array.control_names);
        autoRunLabel = localized.getString(R.string.touch_auto_run);
        prefs = context.getSharedPreferences(TouchInput.PREFERENCES, Context.MODE_PRIVATE);
        lookSensitivity = prefs.getInt(TouchInput.LOOK, TouchInput.DEFAULT_SENSITIVITY);
        aimSensitivity = prefs.getInt(TouchInput.AIM, TouchInput.DEFAULT_SENSITIVITY);
        java.util.Arrays.fill(pointers, NO_POINTER);
        resetLayout();
        allowAutoRun = prefs.getBoolean("allow_auto_run", allowAutoRun);
        for (int i = STICK; i < COUNT; i++)
            for (int k = 0; k < 4; k++)
                layout[i][k] = prefs.getFloat(i + "_" + k, layout[i][k]);
        for (int i = STICK; i < COLLAPSE; i++)
            primary[i] = prefs.getBoolean("primary_" + i, primary[i]);
        setBackgroundColor(Color.TRANSPARENT);
        setFocusable(false);
        setClickable(true);

        fillPaint.setColor(Color.argb(76, 18, 22, 28));
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeWidth(dp(2));
        strokePaint.setColor(Color.argb(185, 235, 239, 245));
        textPaint.setColor(Color.WHITE);
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setFakeBoldText(true);
    }

    void resetLayout() {
        allowAutoRun = true;
        for (int i = STICK; i < COUNT; i++) {
            System.arraycopy(DEFAULTS[i], 0, layout[i], 0, 3);
            layout[i][3] = 65;
            // Keep movement, inventory, use, fire, menu and aiming through sprint in reach.
            primary[i] = i <= CONTROL_ESCAPE || (i >= 9 && i <= 13);
        }
        expanded = false;
        if (selected < COLLAPSE && !primary[selected]) {
            selected = CONTROL_FIRE;
        }
        invalidate();
    }

    void saveLayout() {
        android.content.SharedPreferences.Editor editor = prefs.edit();
        editor.putBoolean("allow_auto_run", allowAutoRun);
        for (int i = STICK; i < COUNT; i++)
            for (int k = 0; k < 4; k++)
                editor.putFloat(i + "_" + k, layout[i][k]);
        for (int i = STICK; i < COLLAPSE; i++)
            editor.putBoolean("primary_" + i, primary[i]);
        editor.apply();
    }

    float property(int index) {
        return layout[selected][index];
    }

    void setProperty(int index, float value) {
        layout[selected][index] = value;
        invalidate();
    }

    private float radius(int i) {
        return getHeight() * layout[i][2] / 100;
    }

    private float center(int i, int axis) {
        float length = axis == 0 ? getWidth() : getHeight();
        return Math.max(radius(i), Math.min(length - radius(i), layout[i][axis] * length / 100));
    }

    boolean pinned() {
        return primary[selected];
    }

    void pin(boolean value) {
        primary[selected] = value;
        expanded = !value;
        invalidate();
    }

    void select(int id) {
        selected = id;
        expanded = id < COLLAPSE && !primary[id];
        onSelection.run();
        invalidate();
    }

    private boolean visible(int id) {
        if (id == COLLAPSE)
            return true;
        if (onSelection == null && layout[id][3] == 0)
            return false;
        if (collapsed)
            return id == CONTROL_ESCAPE;
        return id == MORE || expanded || primary[id];
    }

    private int hit(float x, float y) {
        int result = NO_POINTER;
        float best = Float.MAX_VALUE;
        for (int i = STICK; i < COUNT; i++) {
            if (!visible(i))
                continue;
            float distance = (float)Math.hypot(x - center(i, 0), y - center(i, 1));
            if (distance <= radius(i) && distance < best) {
                best = distance;
                result = i;
            }
        }
        return result;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        float lock = input.lockProgress(SystemClock.uptimeMillis(), ViewConfiguration.getLongPressTimeout());
        for (int i = STICK; i < COUNT; i++) {
            if (!visible(i))
                continue;
            float x = center(i, 0), y = center(i, 1), r = radius(i);
            float alpha = layout[i][3] / 100;
            if (onSelection != null)
                alpha = Math.max(.35f, alpha);

            boolean highlight = pointers[i] != NO_POINTER || (onSelection != null && selected == i)
                || (i == CONTROL_SPRINT && (input.sprint || input.sprintQueued))
                || (i == STICK && input.autoRun);
            strokePaint.setColor(highlight ? 0xffffc45c : Color.WHITE);
            strokePaint.setAlpha((int)(220 * alpha));
            fillPaint.setAlpha((int)((highlight ? 185 : 95) * alpha));
            textPaint.setAlpha((int)(255 * alpha));
            canvas.drawCircle(x, y, r, fillPaint);
            canvas.drawCircle(x, y, r, strokePaint);
            if (i == STICK && lock < 0 && !input.autoRun) {
                float dx = highlight && onSelection == null ? joystickX - x : 0;
                float dy = highlight && onSelection == null ? joystickY - y : 0;
                float scale = Math.max(1, (float)Math.hypot(dx, dy) / (.65f * r));
                canvas.drawCircle(x + dx / scale, y + dy / scale, r * .34f, strokePaint);
            } else {
                String label = i == COLLAPSE && collapsed ? "+" :
                    i == MORE && expanded ? "−" : labels[i - STICK];
                if (i == STICK) {
                    // The thumb covers Sprint, so confirm the lock on the exposed stick.
                    label = autoRunLabel;
                    if (lock >= 0) {
                        textPaint.setAlpha((int)(255 * alpha * lock));
                        strokePaint.setStrokeWidth(dp(4));
                        strokePaint.setAlpha((int)(255 * alpha));
                        canvas.drawArc(x - r, y - r, x + r, y + r, -90, 360 * lock, false, strokePaint);
                        strokePaint.setStrokeWidth(dp(2));
                        if (lock < 1)
                            postInvalidateOnAnimation();
                    }
                } else if (i == CONTROL_SPRINT && (input.autoRun || lock >= 1))
                    label = autoRunLabel;
                textPaint.setTextSize(r * .7f);
                if (textPaint.measureText(label) > r * 1.7f)
                    textPaint.setTextSize(textPaint.getTextSize() * r * 1.7f / textPaint.measureText(label));
                canvas.drawText(label, x, y - (textPaint.ascent() + textPaint.descent()) / 2, textPaint);
            }
        }
    }

    private void edit(MotionEvent event) {
        float x = event.getX(), y = event.getY();
        if (event.getActionMasked() == MotionEvent.ACTION_DOWN) {
            int id = hit(x, y);
            if (id == NO_POINTER)
                return;
            selected = id;
            pointers[id] = event.getPointerId(0);
            dragX = x - center(id, 0);
            dragY = y - center(id, 1);
            onSelection.run();
        } else if (event.getActionMasked() == MotionEvent.ACTION_MOVE) {
            if (pointers[selected] != event.getPointerId(0))
                return;
            layout[selected][0] = 100 * (x - dragX) / getWidth();
            layout[selected][1] = 100 * (y - dragY) / getHeight();
            layout[selected][0] = 100 * center(selected, 0) / getWidth();
            layout[selected][1] = 100 * center(selected, 1) / getHeight();
        } else {
            pointers[selected] = NO_POINTER;
        }
        invalidate();
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (onSelection != null) {
            edit(event);
            return true;
        }
        final int action = event.getActionMasked();
        final int index = event.getActionIndex();

        if (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN) {
            capturePointer(event.getPointerId(index), event.getX(index), event.getY(index), event.getEventTime());
        } else if (action == MotionEvent.ACTION_MOVE) {
            updatePointers(event);
        } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_POINTER_UP) {
            releasePointer(event.getPointerId(index), event.getX(index), event.getY(index), event.getEventTime());
        } else if (action == MotionEvent.ACTION_CANCEL) {
            releaseAllControls();
        }

        return true;
    }

    void releaseAllControls() {
        for (int control = CONTROL_FORWARD; control < COLLAPSE; ++control)
            setControl(control, false);
        if (mousePointer != NO_POINTER)
            XRayActivity.clickTouchMouse(false);
        java.util.Arrays.fill(pointers, NO_POINTER);
        mousePointer = NO_POINTER;
        input.resetMotion();
        input.stop();
        invalidate();
    }

    private void capturePointer(int pointerId, float x, float y, long time) {
        int id = hit(x, y);
        if (id != NO_POINTER)
            invalidate();
        if (id == MORE) {
            expanded = !expanded;
            return;
        }
        if (id == COLLAPSE) {
            releaseAllControls();
            collapsed = !collapsed;
            return;
        }
        if (id != NO_POINTER) {
            if (pointers[id] != NO_POINTER)
                return;
            pointers[id] = pointerId;
            if (id == STICK) {
                updateStick(x, y, time);
                return;
            }
            if (id == CONTROL_AIM) {
                aimX = x;
                aimY = y;
            }
            if (id == CONTROL_AIM || id == CONTROL_FIRE)
                tapCandidate = false;
            if (id == CONTROL_SPRINT) {
                input.pressSprint(pointers[STICK] != NO_POINTER);
                updateMovement();
            } else {
                if (id == CONTROL_INVENTORY || id == CONTROL_ESCAPE || id == CONTROL_MAP || id == CONTROL_USE
                    || id == CONTROL_AIM || id == CONTROL_FIRE || id == CONTROL_CROUCH) {
                    input.cancelSprint();
                    updateMovement();
                }
                setControl(id, true);
            }
            if (!primary[id])
                expanded = false;
        } else if (mousePointer == NO_POINTER) {
            mousePointer = pointerId;
            mouseX = mouseDownX = x;
            mouseY = mouseDownY = y;
            tapCandidate = pointers[CONTROL_AIM] == NO_POINTER && pointers[CONTROL_FIRE] == NO_POINTER;
            mouseDownTime = SystemClock.uptimeMillis();
        }
    }

    private void updatePointers(MotionEvent event) {
        for (int index = 0; index < event.getPointerCount(); ++index) {
            int pointerId = event.getPointerId(index);
            float x = event.getX(index);
            float y = event.getY(index);
            if (pointerId == pointers[STICK]) {
                if (joystickX != x || joystickY != y) {
                    updateStick(x, y, event.getEventTime());
                    invalidate();
                }
            } else if (pointerId == mousePointer) {
                if (tapCandidate && Math.hypot(x - mouseDownX, y - mouseDownY) > touchSlop)
                    tapCandidate = false;
                moveCamera(x - mouseX, y - mouseY);
                mouseX = x;
                mouseY = y;
            } else if (pointerId == pointers[CONTROL_AIM]) {
                // Dragging the aim button adjusts the view. When another
                // finger already controls the camera, let that finger aim.
                if (mousePointer == NO_POINTER)
                    moveCamera(x - aimX, y - aimY);
                aimX = x;
                aimY = y;
            }
        }
    }

    private void releasePointer(int pointerId, float x, float y, long time) {
        if (pointerId != mousePointer)
            invalidate();
        if (pointerId == pointers[STICK]) {
            if (joystickX != x || joystickY != y)
                updateStick(x, y, time);
            pointers[STICK] = NO_POINTER;
            input.releaseStick(time, ViewConfiguration.getLongPressTimeout());
            updateMovement();
        } else if (pointerId != mousePointer) {
            for (int id = CONTROL_INVENTORY; id < COLLAPSE; id++) {
                if (pointers[id] == pointerId) {
                    if (id == CONTROL_AIM && mousePointer == NO_POINTER)
                        moveCamera(x - aimX, y - aimY);
                    pointers[id] = NO_POINTER;
                    if (id != CONTROL_SPRINT)
                        setControl(id, false);
                    break;
                }
            }
        } else {
            moveCamera(x - mouseX, y - mouseY);
            mousePointer = NO_POINTER;
            float travel = (float)Math.hypot(x - mouseDownX, y - mouseDownY);
            long duration = SystemClock.uptimeMillis() - mouseDownTime;
            if (tapCandidate && travel <= touchSlop && duration < ViewConfiguration.getLongPressTimeout()) {
                XRayActivity.clickTouchMouseAt(x, y, getWidth(), getHeight());
            }
        }
    }

    private void moveCamera(float dx, float dy) {
        input.move(dx, dy, pointers[CONTROL_AIM] != NO_POINTER ? aimSensitivity : lookSensitivity);
        if (input.deltaX != 0 || input.deltaY != 0)
            XRayActivity.moveTouchMouse(input.deltaX, input.deltaY);
    }

    private void updateStick(float x, float y, long time) {
        joystickX = x;
        joystickY = y;
        float dx = x - center(STICK, 0), dy = y - center(STICK, 1);
        float sx = x - center(CONTROL_SPRINT, 0), sy = y - center(CONTROL_SPRINT, 1);
        float r = radius(CONTROL_SPRINT);
        boolean overSprint = visible(CONTROL_SPRINT) && Math.hypot(dx, dy) > radius(STICK)
            && sx * sx + sy * sy <= r * r && pointers[CONTROL_SPRINT] == NO_POINTER
            && pointers[CONTROL_AIM] == NO_POINTER && pointers[CONTROL_FIRE] == NO_POINTER;
        input.steer(dx, dy, radius(STICK) * .25f, overSprint);
        if (overSprint && allowAutoRun)
            input.trackLock(sx, sy, r, touchSlop, time);
        updateMovement();
    }

    private void updateMovement() {
        setControl(CONTROL_LEFT, input.left);
        setControl(CONTROL_RIGHT, input.right);
        setControl(CONTROL_FORWARD, input.forward);
        setControl(CONTROL_BACK, input.back);
        setControl(CONTROL_SPRINT, input.sprint);
    }

    private void setControl(int control, boolean pressed) {
        int bit = 1 << control;
        boolean wasPressed = (activeMask & bit) != 0;
        if (wasPressed == pressed)
            return;
        if (pressed)
            activeMask |= bit;
        else
            activeMask &= ~bit;
        XRayActivity.setTouchControl(control, pressed);
    }

    private float dp(float value) {
        return value * density;
    }
}
