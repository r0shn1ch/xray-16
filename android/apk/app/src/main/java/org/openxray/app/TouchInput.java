package org.openxray.app;

/** Relative touch motion and the movement actions shared by the stick and sprint button. */
final class TouchInput {
    static final String PREFERENCES = "touch_layout";
    static final int DEFAULT_SENSITIVITY = 100;
    static final String LOOK = "look_sensitivity";
    static final String AIM = "aim_sensitivity";

    private float remainderX, remainderY;
    int deltaX, deltaY;
    boolean forward, back, left, right, sprint, sprintQueued, autoRun;
    private long lockStart = -1;
    private float lockX, lockY;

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
        lockStart = -1;
        if (autoRun) {
            stop();
        } else if (!stickActive || !(forward || back || left || right)) {
            // A tap at rest can prepare a sprint, but must never move the actor.
            sprintQueued = !sprintQueued;
        } else if (forward) {
            sprint = true;
            left = right = false;
        }
    }

    void steer(float dx, float dy, float deadZone, boolean overSprint) {
        if (autoRun)
            stop();
        if (overSprint) {
            forward = sprint = true;
            back = left = right = sprintQueued = false;
            return;
        }

        // Small lateral drift must not send a strafe key, which cancels sprint in the game.
        lockStart = -1;
        forward = dy < -deadZone;
        back = dy > deadZone;
        sprint = (sprint || sprintQueued) && forward && Math.abs(dx) < -dy;
        left = !sprint && dx < -deadZone;
        right = !sprint && dx > deadZone;
        if (forward || back || left || right)
            sprintQueued = false;
    }

    void trackLock(float x, float y, float radius, int slop, long time) {
        // Enter through the center. Allow finger jitter once the hold has begun.
        if (lockStart >= 0 && Math.hypot(x - lockX, y - lockY) <= slop)
            return;
        lockStart = -1;
        if (sprint && Math.hypot(x, y) <= radius * .5f) {
            lockStart = time;
            lockX = x;
            lockY = y;
        }
    }

    float lockProgress(long time, int timeout) {
        if (lockStart < 0)
            return -1;
        return Math.min(1, (time - lockStart) / (float)Math.max(1, timeout));
    }

    void releaseStick(long time, int timeout) {
        if (sprint && lockProgress(time, timeout) >= 1) {
            autoRun = true;
            lockStart = -1;
        } else {
            stop();
        }
    }

    void cancelSprint() {
        if (autoRun)
            stop();
        sprint = sprintQueued = false;
        lockStart = -1;
    }

    void stop() {
        forward = back = left = right = sprint = sprintQueued = autoRun = false;
        lockStart = -1;
    }
}
