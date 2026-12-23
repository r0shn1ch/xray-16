"""Exercise touch movement and relative motion without an Android runtime."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
JAVA = ROOT / "android/apk/app/src/main/java/org/openxray/app"


class AndroidTouchInputTest(unittest.TestCase):
    def test_sprint_stick_handoff_and_subpixel_aim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "TouchCheck.java"
            source.write_text(r"""
                package org.openxray.app;
                public class TouchCheck {
                    static final int TIMEOUT = 500;

                    static void drag(TouchInput input, int x, int y, long time) {
                        input.steer(x, -152 + y, 25, true);
                        input.trackLock(x, y, 40, 8, time);
                    }

                    public static void main(String[] args) {
                        TouchInput input = new TouchInput();
                        // Sprint is a single press, independent of the finger that steers.
                        input.steer(-5, -85, 25, false);
                        assert input.forward && !input.sprint;
                        input.pressSprint(true);
                        assert input.forward && input.sprint && !input.autoRun;
                        input.steer(34, -88, 25, false);
                        assert input.forward && input.sprint && !input.right;
                        input.steer(0, -4, 25, false);
                        assert !input.forward && !input.sprint;
                        input.steer(0, -75, 25, false);
                        assert input.forward && !input.sprint;
                        input.pressSprint(true);
                        input.releaseStick(1000, TIMEOUT);
                        assert !input.forward && !input.sprint;

                        // Merely crossing Sprint, lifting inside it, or holding the rim never locks.
                        drag(input, 0, 0, 1000);
                        assert input.forward && input.sprint && !input.autoRun;
                        input.releaseStick(1000 + TIMEOUT - 1, TIMEOUT);
                        assert !input.autoRun && !input.forward && !input.sprint;
                        drag(input, 0, 34, 2000);
                        input.releaseStick(4000, TIMEOUT);
                        assert !input.autoRun && !input.forward;
                        drag(input, 15, 0, 5000);
                        drag(input, -15, 0, 5400);
                        input.releaseStick(5600, TIMEOUT);
                        assert !input.autoRun && !input.forward;
                        drag(input, 0, 0, 6000);
                        input.steer(0, -75, 25, false);
                        input.releaseStick(7200, TIMEOUT);
                        assert !input.autoRun && !input.sprint;

                        // Only a deliberate hold and release locks movement. Tolerate small jitter.
                        input.steer(0, -66, 25, false);
                        drag(input, 18, 0, 8000);
                        drag(input, 22, 1, 8250);
                        assert input.lockProgress(8250, TIMEOUT) == .5f && !input.autoRun;
                        input.releaseStick(8000 + TIMEOUT, TIMEOUT);
                        input.move(8, -9, 100);
                        assert input.autoRun && input.forward && input.sprint;
                        input.steer(0, 0, 25, false);
                        assert !input.autoRun && !input.forward && !input.sprint;
                        drag(input, 0, 0, 9000);
                        input.releaseStick(9500, TIMEOUT);
                        assert input.autoRun;
                        input.steer(92, -31, 25, false);
                        assert input.forward && !input.sprint && input.right && !input.autoRun;
                        input.steer(-70, 65, 25, false);
                        assert !input.forward && !input.sprint && input.left && input.back && !input.right;
                        input.steer(8, -9, 25, false);
                        assert !input.forward && !input.back && !input.left && !input.right && !input.sprint;

                        // Tap before moving, then push the stick. The button alone never walks.
                        input.pressSprint(false);
                        assert input.sprintQueued && !input.forward && !input.sprint && !input.autoRun;
                        input.steer(0, 0, 25, false);
                        input.steer(0, -75, 25, false);
                        assert input.sprint && input.forward && !input.autoRun && !input.sprintQueued;
                        input.releaseStick(9700, TIMEOUT);
                        assert !input.sprint && !input.forward;
                        input.pressSprint(false);
                        input.pressSprint(false);
                        assert !input.sprintQueued && !input.forward && !input.sprint && !input.autoRun;
                        drag(input, 0, 0, 10000);
                        input.releaseStick(10500, TIMEOUT);
                        input.pressSprint(false);
                        assert !input.forward && !input.sprint && !input.autoRun && !input.sprintQueued;
                        drag(input, 0, 0, 11000);
                        input.cancelSprint();
                        input.releaseStick(12000, TIMEOUT);
                        assert !input.forward && !input.autoRun && !input.sprint;
                        drag(input, 0, 0, 13000);
                        input.stop();
                        input.releaseStick(14000, TIMEOUT);
                        assert !input.forward && !input.autoRun && !input.sprint;
                        input.steer(8, 41, 25, false);
                        input.pressSprint(true);
                        assert input.back && !input.forward && !input.sprint;
                        input.releaseStick(15000, TIMEOUT);
                        // The layout can disable the hold gesture while preserving direct sprint.
                        input.steer(2, -152, 25, true);
                        assert input.forward && input.sprint;
                        input.releaseStick(18000, TIMEOUT);
                        assert !input.autoRun && !input.forward;

                        // The same swipe, batched differently by the touchscreen, must turn
                        // the camera by the same number of counts on both axes.
                        for (int sensitivity : new int[]{25, 50, 100, 145, 300}) {
                            input.resetMotion();
                            int x = 0, y = 0;
                            for (int i = 0; i < 1600; i++) {
                                input.move(0.125f, -0.25f, sensitivity);
                                x += input.deltaX;
                                y += input.deltaY;
                            }
                            assert x == 2 * sensitivity && y == -4 * sensitivity;
                            input.move(-200, 400, sensitivity);
                            assert input.deltaX == -x && input.deltaY == -y;
                        }
                        input.move(.4f, -.4f, 100);
                        input.resetMotion();
                        input.move(.4f, -.4f, 100);
                        assert input.deltaX == 0 && input.deltaY == 0;
                    }
                }
            """, encoding="utf-8")
            compiler = ["javac"] if shutil.which("javac") else ["java", "-m", "jdk.compiler/com.sun.tools.javac.Main"]
            subprocess.run([*compiler, "-encoding", "UTF-8", "-d", root, JAVA / "TouchInput.java", source], check=True)
            subprocess.run(["java", "-ea", "-cp", root, "org.openxray.app.TouchCheck"], check=True)


if __name__ == "__main__":
    unittest.main()
