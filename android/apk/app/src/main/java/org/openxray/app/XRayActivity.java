package org.openxray.app;

import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.util.Log;
import android.view.Display;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;

import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.Date;
import java.util.Locale;
import java.nio.charset.StandardCharsets;

import org.libsdl.app.SDLActivity;

/**
 * SDL entry point for the Android renderer bring-up APK.
 *
 * The launcher selects auto, GLES or Vulkan for the game; the separate smoke
 * mode runs native renderer probes without proprietary game data. Java-side lifecycle and
 * uncaught-exception records are written to app-specific external storage so
 * a phone test remains diagnosable without root access.
 */
public final class XRayActivity extends SDLActivity {
    private static final String TAG = "OpenXRay";
    private File diagnosticsFile;
    private boolean immersiveMode = true;
    private TouchControlsView touchControls;
    private final Map<Integer, AndroidVideoPlayer> videoPlayers = new HashMap<>();
    private int nextVideoPlayerId = 1;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        // Apply orientation before SDL creates its SurfaceView.
        // Doing it after super.onCreate leaves the first drawable portrait
        // and forces a destructive surface recreation during native startup.
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
        if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_KEEP_SCREEN_ON, true))
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        immersiveMode = getIntent().getBooleanExtra(LauncherActivity.EXTRA_IMMERSIVE, true);
        try {
            diagnosticsFile = createDiagnosticsFile();
        } catch (RuntimeException error) {
            Log.e(TAG, "Unable to initialize diagnostics storage", error);
            diagnosticsFile = null;
        }
        installCrashHandler();
        writeDiagnostic("activity onCreate; version=" + BuildConfig.VERSION_NAME
                + "; code=" + BuildConfig.VERSION_CODE + "; sdk=" + Build.VERSION.SDK_INT
                + "; abi=" + (Build.SUPPORTED_ABIS.length == 0 ? "unknown" : Build.SUPPORTED_ABIS[0]));
        try {
            super.onCreate(savedInstanceState);
            if (mSurface == null) {
                writeDiagnostic("SDL did not create a surface");
                return;
            }
            // Native UI provides focus feedback. Android's default decoration
            // would tint the entire SDL surface after the keyboard closes.
            mSurface.setDefaultFocusHighlightEnabled(false);
            configureGameSurfaceFrameRate();
            if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_TOUCH_CONTROLS, true)) {
                touchControls = new TouchControlsView(this);
                addContentView(touchControls, new ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
            }
            applyImmersiveMode();
        } catch (RuntimeException error) {
            writeDiagnostic("SDL activity startup failed: " + Log.getStackTraceString(error));
            throw error;
        }
    }

    private void configureGameSurfaceFrameRate() {
        int rendererMode = getIntent().getIntExtra(
                LauncherActivity.EXTRA_RENDERER_MODE, LauncherActivity.RENDERER_VULKAN);
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R
                || rendererMode == LauncherActivity.RENDERER_GLES
                || getIntent().getBooleanExtra(LauncherActivity.EXTRA_RENDERER_SMOKE, false))
            return;

        mSurface.getHolder().addCallback(new SurfaceHolder.Callback() {
            @Override
            public void surfaceCreated(SurfaceHolder holder) {}

            @Override
            public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
                Display display = mSurface.getDisplay();
                Surface surface = holder.getSurface();
                if (display == null || !surface.isValid())
                    return;

                // Use the display mode rather than the app's potentially throttled refresh rate.
                float rate = display.getMode().getRefreshRate();
                if (rate <= 0f)
                    return;
                try {
                    surface.setFrameRate(rate, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT);
                    writeDiagnostic("game surface frame rate requested=" + rate);
                } catch (IllegalArgumentException error) {
                    writeDiagnostic("game surface frame rate request failed: " + error.getMessage());
                }
            }

            @Override
            public void surfaceDestroyed(SurfaceHolder holder) {}
        });
    }

    @Override
    protected void onResume() {
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
        super.onResume();
        if (mSurface != null)
            applyImmersiveMode();
        writeDiagnostic("activity onResume");
    }

    @Override
    protected void onPause() {
        if (touchControls != null)
            touchControls.releaseAllControls();
        writeDiagnostic("activity onPause");
        super.onPause();
    }

    @Override
    protected void onStop() {
        writeDiagnostic("activity onStop");
        super.onStop();
    }

    @Override
    public void onLowMemory() {
        writeDiagnostic("activity onLowMemory");
        super.onLowMemory();
    }

    @Override
    public void onTrimMemory(int level) {
        writeDiagnostic("activity onTrimMemory level=" + level);
        super.onTrimMemory(level);
    }

    @Override
    public void onBackPressed() {
        // Keep the SDL Activity and its native surface owner alive underneath
        // the launcher. A subsequent REORDER_TO_FRONT then reattaches to the
        // same engine instead of constructing another SDL entry point.
        Intent launcher = new Intent(this, LauncherActivity.class);
        launcher.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        startActivity(launcher);
        writeDiagnostic("engine activity moved behind launcher");
    }

    @Override
    public void superOnBackPressed() {
        onBackPressed();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        // A launcher reattach intent intentionally has no engine arguments.
        // Keep the original launch intent so an Activity recreation cannot
        // silently lose the selected game root or profile.
        writeDiagnostic("existing engine activity brought to foreground");
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
        applyImmersiveMode();
    }

    @Override
    public void setOrientationBis(int width, int height, boolean resizable, String hint) {
        // SDL calls this from native startup after Activity.onCreate(). Its
        // default implementation derives an orientation from the requested
        // window size and can overwrite the manifest/runtime landscape lock.
        // On several phones that leaves a landscape Surface containing a
        // portrait-rotated image. The engine Activity is always landscape;
        // the launcher remains independently locked to portrait.
        writeDiagnostic("SDL orientation request ignored; width=" + width
                + "; height=" + height + "; resizable=" + resizable + "; hint=" + hint);
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
    }

    @Override
    protected void onDestroy() {
        writeDiagnostic("activity onDestroy");
        synchronized (videoPlayers) {
            for (AndroidVideoPlayer player : videoPlayers.values())
                player.close();
            videoPlayers.clear();
        }
        super.onDestroy();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus)
            applyImmersiveMode();
    }

    @Override
    protected String[] getLibraries() {
        // SDL2 is linked statically into libmain.so for this APK.
        return new String[] { "main" };
    }

    @Override
    protected String[] getArguments() {
        boolean rendererSmoke = getIntent().getBooleanExtra(LauncherActivity.EXTRA_RENDERER_SMOKE, false);
        boolean vulkanRendererSmoke = getIntent().getBooleanExtra(LauncherActivity.EXTRA_RENDERER_VULKAN_SMOKE, false);
        String selectedPath = getIntent().getStringExtra(LauncherActivity.EXTRA_GAME_PATH);
        boolean gamepadEnabled = getIntent().getBooleanExtra(LauncherActivity.EXTRA_GAMEPAD_ENABLED, false);
        boolean splashEnabled = getIntent().getBooleanExtra(LauncherActivity.EXTRA_SPLASH_ENABLED, false);
        int gameVariant = getIntent().getIntExtra(LauncherActivity.EXTRA_GAME_VARIANT, 3);
        String[] additionalArgs = getIntent().getStringArrayExtra(LauncherActivity.EXTRA_ADDITIONAL_ARGS);
        int rendererMode = getIntent().getIntExtra(
                LauncherActivity.EXTRA_RENDERER_MODE, LauncherActivity.RENDERER_VULKAN);
        boolean showFps = getIntent().getBooleanExtra(LauncherActivity.EXTRA_SHOW_FPS, true);
        ArrayList<String> args = new ArrayList<>();
        // SessionLogs already owns a unique Android engine journal. The core
        // callback writes there, so a second native log would duplicate it.
        args.add("-nolog");

        if (rendererSmoke) {
            args.add(vulkanRendererSmoke ? "-renderer-vulkan-smoke" : "-renderer-smoke");
            args.add("-nogame");
        } else if (selectedPath != null && !selectedPath.isEmpty()) {
            // The Android data path is slow and fragmented on many devices.
            // Disabling the desktop prefetch worker keeps a new-game load
            // single-threaded and avoids the post-loading stall/crash seen
            // when the cache races the ALife bootstrap.
            args.add("-noprefetch");
            args.add("-android-lazy-textures");
            args.add("-android-game-root-hex");
            args.add(encodeHex(selectedPath));
            String gameArg = OptionCatalog.value(OptionCatalog.GAME_ARGS, gameVariant, 0);
            if (!gameArg.isEmpty())
                args.add(gameArg);
        } else {
            args.add("-headless-smoke");
        }

        if (!rendererSmoke) {
            String rendererArg = OptionCatalog.value(OptionCatalog.RENDERER_ARGS, rendererMode, 0);
            args.add(rendererArg);
            writeDiagnostic("native gameplay renderer request=" + rendererArg);

            int renderScale = getIntent().getIntExtra(LauncherActivity.EXTRA_RENDER_SCALE, 0);
            int renderWidth = getIntent().getIntExtra(LauncherActivity.EXTRA_RENDER_WIDTH, 0);
            int renderHeight = getIntent().getIntExtra(LauncherActivity.EXTRA_RENDER_HEIGHT, 0);
            if (renderScale == 0 && renderWidth > 0 && renderHeight > 0) {
                args.add("-android-render-width");
                args.add(Integer.toString(Math.max(320, renderWidth)));
                args.add("-android-render-height");
                args.add(Integer.toString(Math.max(320, renderHeight)));
            } else {
                args.add("-android-render-scale");
                args.add(Integer.toString(renderScale > 0 ? renderScale : 50));
            }
            if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_RENDER_AUTO, true))
                args.add("-android-render-auto");
            int preset = getIntent().getIntExtra(LauncherActivity.EXTRA_GRAPHICS_PRESET, 0);
            String presetName = OptionCatalog.value(OptionCatalog.GRAPHICS_PRESETS, preset, 0);
            if (!presetName.isEmpty()) {
                args.add("-android-mobile-preset");
                args.add(presetName);
            }
            for (VulkanQualityOption option : VulkanQualityOption.values()) {
                int value = getIntent().getIntExtra(option.extra(), -1);
                if (option.selection(value) != 0) {
                    args.add(option.argument());
                    args.add(Integer.toString(value));
                }
            }
            if (showFps)
                args.add("-android-show-fps");
        }

        // The smoke test validates Vulkan explicitly. In gameplay the layer
        // allocates additional state for every level resource and draw; keep
        // it opt-in through additional arguments for targeted diagnosis.
        if (vulkanRendererSmoke)
            args.add("-vk_validation");
        if (BuildConfig.EXPORT_SHADERS_XR && !rendererSmoke)
            args.add("-vk_export_shaders_xr");

        if (!gamepadEnabled)
            args.add("-no_gamepad");
        if (!splashEnabled)
            args.add("-nosplash");
        if (additionalArgs != null) {
            for (String argument : additionalArgs) {
                if (argument != null && !argument.isEmpty())
                    args.add(argument);
            }
        }

        String[] result = args.toArray(new String[0]);
        writeDiagnostic("native arguments: " + String.join(" ", result));
        return result;
    }

    static void setTouchControl(int control, boolean pressed) {
        nativeSetTouchControl(control, pressed);
    }

    static void moveTouchMouse(float deltaX, float deltaY) {
        nativeMoveTouchMouse(deltaX, deltaY);
    }

    static void clickTouchMouse(boolean pressed) {
        nativeClickTouchMouse(pressed);
    }

    static void clickTouchMouseAt(float x, float y, int viewWidth, int viewHeight) {
        nativeClickTouchMouseAt(x, y, viewWidth, viewHeight);
    }

    public int[] createAndroidVideoDecoder(String path) {
        AndroidVideoPlayer player = AndroidVideoPlayer.open(path);
        if (player == null)
            return null;
        synchronized (videoPlayers) {
            int id = nextVideoPlayerId++;
            if (id <= 0) {
                nextVideoPlayerId = 2;
                id = 1;
            }
            while (videoPlayers.containsKey(id)) {
                id = nextVideoPlayerId++;
                if (nextVideoPlayerId <= 0)
                    nextVideoPlayerId = 1;
            }
            videoPlayers.put(id, player);
            return new int[] {id, player.width(), player.height()};
        }
    }

    public void playAndroidVideoDecoder(int id, boolean looped, int timeMs) {
        synchronized (videoPlayers) {
            AndroidVideoPlayer player = videoPlayers.get(id);
            if (player != null)
                player.play(looped, timeMs);
        }
    }

    public void stopAndroidVideoDecoder(int id) {
        synchronized (videoPlayers) {
            AndroidVideoPlayer player = videoPlayers.get(id);
            if (player != null)
                player.stop();
        }
    }

    public boolean isAndroidVideoDecoderPlaying(int id) {
        synchronized (videoPlayers) {
            AndroidVideoPlayer player = videoPlayers.get(id);
            return player != null && player.isPlaying();
        }
    }

    public byte[] updateAndroidVideoDecoder(int id, int timeMs) {
        synchronized (videoPlayers) {
            AndroidVideoPlayer player = videoPlayers.get(id);
            return player == null ? null : player.update(timeMs);
        }
    }

    public void releaseAndroidVideoDecoder(int id) {
        synchronized (videoPlayers) {
            AndroidVideoPlayer player = videoPlayers.remove(id);
            if (player != null)
                player.close();
        }
    }

    private static native void nativeSetTouchControl(int control, boolean pressed);
    private static native void nativeMoveTouchMouse(float deltaX, float deltaY);
    private static native void nativeClickTouchMouse(boolean pressed);
    private static native void nativeClickTouchMouseAt(float x, float y, int viewWidth, int viewHeight);

    private void applyImmersiveMode() {
        if (!immersiveMode)
            return;
        getWindow().getDecorView().setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                        | View.SYSTEM_UI_FLAG_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
    }

    private String encodeHex(String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        StringBuilder result = new StringBuilder(bytes.length * 2);
        for (byte item : bytes)
            result.append(String.format(Locale.US, "%02x", item & 0xff));
        return result.toString();
    }

    private File createDiagnosticsFile() {
        try {
            String enginePath = getIntent().getStringExtra(LauncherActivity.EXTRA_ENGINE_LOG);
            String activityPath = getIntent().getStringExtra(LauncherActivity.EXTRA_ACTIVITY_LOG);
            if (activityPath == null || activityPath.isEmpty())
                throw new IOException("Missing activity log path");
            SessionLogs.activate(enginePath);
            File activity = new File(activityPath);
            if (!activity.isFile()) throw new IOException("Activity log was not created: " + activity);
            return activity;
        } catch (IOException | SecurityException error) {
            Log.e(TAG, "Unable to activate launcher log session", error);
            try {
                SessionLogs.Session fallback = SessionLogs.start(this,
                        getIntent().getStringExtra(LauncherActivity.EXTRA_GAME_PATH));
                SessionLogs.activate(fallback.engine.getAbsolutePath());
                return fallback.activity;
            } catch (IOException fallback) {
                throw new IllegalStateException("Unable to create diagnostics", fallback);
            }
        }
    }

    private void installCrashHandler() {
        final Thread.UncaughtExceptionHandler previous = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler((thread, throwable) -> {
            writeDiagnostic("uncaught Java exception on " + thread.getName());
            writeDiagnostic(Log.getStackTraceString(throwable));
            Log.e(TAG, "uncaught Java exception", throwable);
            if (previous != null) {
                previous.uncaughtException(thread, throwable);
            }
        });
    }

    private synchronized void writeDiagnostic(String message) {
        Log.i(TAG, message);
        if (diagnosticsFile == null) {
            try {
                diagnosticsFile = createDiagnosticsFile();
            } catch (RuntimeException error) {
                Log.e(TAG, "Unable to open a timestamped diagnostic log", error);
                return;
            }
        }
        try (PrintWriter writer = new PrintWriter(new FileWriter(diagnosticsFile, true))) {
            String timestamp = new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US)
                    .format(new Date());
            writer.println(timestamp + " " + message);
        } catch (IOException | SecurityException error) {
            Log.e(TAG, "Unable to write diagnostics: " + diagnosticsFile, error);
        }
    }
}
