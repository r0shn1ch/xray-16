package org.openxray.app;

import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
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
import android.widget.ImageView;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Locale;
import java.nio.charset.StandardCharsets;

import org.libsdl.app.SDLActivity;

public final class XRayActivity extends SDLActivity {
    private static final String TAG = "OpenXRay";
    private boolean immersiveMode = true;
    private TouchControlsView touchControls;
    private ImageView startupLogo;
    private final Map<Integer, AndroidVideoPlayer> videoPlayers = new HashMap<>();
    private int nextVideoPlayerId = 1;

    private void applyGameOrientation() {
        boolean rotate = getIntent().getBooleanExtra(LauncherActivity.EXTRA_ROTATE_LANDSCAPE, false);
        setRequestedOrientation(rotate ? ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                                       : ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        // Apply orientation before SDL creates its SurfaceView.
        // Doing it after super.onCreate leaves the first drawable portrait
        // and forces a destructive surface recreation during native startup.
        applyGameOrientation();
        if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_KEEP_SCREEN_ON, true))
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        immersiveMode = getIntent().getBooleanExtra(LauncherActivity.EXTRA_IMMERSIVE, true);
        super.onCreate(savedInstanceState);
        if (mSurface == null)
            return;
        // Native UI provides focus feedback. Android's default decoration
        // would tint the entire SDL surface after the keyboard closes.
        mSurface.setDefaultFocusHighlightEnabled(false);
        configureGameSurfaceFrameRate();
        if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_TOUCH_CONTROLS, true)) {
            touchControls = new TouchControlsView(this);
            addContentView(touchControls, new ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }
        // A separate SDL splash window can initialize EGL before Vulkan.
        // Keep the game surface intact and cover it only during engine startup.
        if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_SPLASH_ENABLED, false) &&
                getIntent().getIntExtra(LauncherActivity.EXTRA_RENDERER_MODE,
                        LauncherActivity.RENDERER_VULKAN) == LauncherActivity.RENDERER_VULKAN &&
                !Arrays.asList(getArguments()).contains("-nosplash")) {
            try (InputStream input = getAssets().open("logo.bmp")) {
                Bitmap logo = BitmapFactory.decodeStream(input);
                if (logo != null) {
                    startupLogo = new ImageView(this);
                    startupLogo.setBackgroundColor(Color.BLACK);
                    startupLogo.setScaleType(ImageView.ScaleType.FIT_CENTER);
                    startupLogo.setImageBitmap(logo);
                    addContentView(startupLogo, new ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
                }
            } catch (IOException error) {
                Log.w(TAG, "Cannot load startup logo", error);
            }
        }
        applyImmersiveMode();
    }

    // Called from CApplication::HideSplash on the engine thread.
    public void dismissStartupLogo() {
        runOnUiThread(() -> {
            if (startupLogo == null)
                return;
            if (startupLogo.getParent() instanceof ViewGroup)
                ((ViewGroup) startupLogo.getParent()).removeView(startupLogo);
            startupLogo.setImageDrawable(null);
            startupLogo = null;
        });
    }

    private void configureGameSurfaceFrameRate() {
        int rendererMode = getIntent().getIntExtra(
                LauncherActivity.EXTRA_RENDERER_MODE, LauncherActivity.RENDERER_VULKAN);
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R
                || rendererMode == LauncherActivity.RENDERER_GLES)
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

                } catch (IllegalArgumentException error) {
                    Log.w(TAG, "Unable to request the display refresh rate", error);

                }
            }

            @Override
            public void surfaceDestroyed(SurfaceHolder holder) {}
        });
    }

    @Override
    protected void onResume() {
        applyGameOrientation();
        super.onResume();
        if (mSurface != null)
            applyImmersiveMode();

    }

    @Override
    protected void onPause() {
        if (touchControls != null)
            touchControls.releaseAllControls();

        super.onPause();
    }

    @Override
    public void onBackPressed() {
        // Keep the SDL Activity and its native surface owner alive underneath
        // the launcher. A subsequent REORDER_TO_FRONT then reattaches to the
        // same engine instead of constructing another SDL entry point.
        Intent launcher = new Intent(this, LauncherActivity.class);
        launcher.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        startActivity(launcher);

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

        applyGameOrientation();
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

        applyGameOrientation();
    }

    @Override
    protected void onDestroy() {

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
        String selectedPath = getIntent().getStringExtra(LauncherActivity.EXTRA_GAME_PATH);
        boolean gamepadEnabled = getIntent().getBooleanExtra(LauncherActivity.EXTRA_GAMEPAD_ENABLED, false);
        boolean splashEnabled = getIntent().getBooleanExtra(LauncherActivity.EXTRA_SPLASH_ENABLED, false);
        int gameVariant = getIntent().getIntExtra(LauncherActivity.EXTRA_GAME_VARIANT, 3);
        String[] additionalArgs = getIntent().getStringArrayExtra(LauncherActivity.EXTRA_ADDITIONAL_ARGS);
        int rendererMode = getIntent().getIntExtra(
                LauncherActivity.EXTRA_RENDERER_MODE, LauncherActivity.RENDERER_VULKAN);
        boolean showFps = getIntent().getBooleanExtra(LauncherActivity.EXTRA_SHOW_FPS, true);
        ArrayList<String> args = new ArrayList<>();
        if (selectedPath != null && !selectedPath.isEmpty()) {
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
        }

        String rendererArg = OptionCatalog.value(OptionCatalog.RENDERER_ARGS, rendererMode, 0);
        args.add(rendererArg);

        if (getIntent().getBooleanExtra(LauncherActivity.EXTRA_RENDER_OVERRIDE, true)) {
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
        }
        int preset = getIntent().getIntExtra(LauncherActivity.EXTRA_GRAPHICS_PRESET, 0);
        String presetName = OptionCatalog.value(OptionCatalog.GRAPHICS_PRESETS, preset, 0);
        if (rendererMode == LauncherActivity.RENDERER_GLES && !presetName.isEmpty()) {
            args.add("-android-mobile-preset");
            args.add(presetName);
        }
        if (showFps)
            args.add("-android-show-fps");
        else
            args.add("-android-hide-fps");

        if (BuildConfig.EXPORT_SHADERS_XR)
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

        return args.toArray(new String[0]);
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
}
