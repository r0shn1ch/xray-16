package org.openxray.app;

/** Relative touch motion and the movement actions shared by the stick and sprint button. */
final class TouchInput {
    static final String PREFERENCES = "touch_layout";
    static final int DEFAULT_SENSITIVITY = 100;
    static final String LOOK = "look_sensitivity";
    static final String AIM = "aim_sensitivity";

    private float remainderX, remainderY;
    int deltaX, deltaY;
    boolean forward, back, left, right, sprint, autoRun;

    void move(float dx, float dy, int sensitivity) {
        // SDL reports integer mouse counts. Carry subpixel motion across touch samples.
        float scale = sensitivity / 100f;
        float x = dx * scale + remainderX;
        float y = dy * scale + remainderY;
        deltaX = Math.round(x);
        deltaY = Math.round(y);
        remainderX = x - deltaX;
        remainderY = y - deltaY;
    }

    void resetMotion() {
        deltaX = deltaY = 0;
        remainderX = remainderY = 0;
    }

    void pressSprint(boolean stickActive) {
        if (autoRun) {
            stop();
        } else if (!stickActive || forward) {
            // With a thumb already on the stick, releasing the stick stops the
            // actor. A standalone press starts forward motion on its own.
            autoRun = !stickActive;
            forward = sprint = true;
            back = left = right = false;
        }
    }

    void steer(float dx, float dy, float deadZone, boolean overSprint) {
        if (overSprint) {
            forward = sprint = autoRun = true;
            back = left = right = false;
            return;
        }

        // Taking over the stick cancels hands-free movement. Small lateral
        // drift must not send a strafe key, which cancels sprint in the game.
        autoRun = false;
        forward = dy < -deadZone;
        back = dy > deadZone;
        sprint = sprint && forward && Math.abs(dx) < -dy;
        left = !sprint && dx < -deadZone;
        right = !sprint && dx > deadZone;
    }

    void releaseStick() {
        if (!autoRun)
            stop();
    }

    void stop() {
        forward = back = left = right = sprint = autoRun = false;
    }
}
