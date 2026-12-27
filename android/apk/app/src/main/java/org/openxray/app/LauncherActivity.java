package org.openxray.app;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.app.PendingIntent;
import android.content.ActivityNotFoundException;
import android.content.pm.PackageInstaller;
import android.content.Intent;
import android.content.Context;
import android.content.res.Configuration;
import java.util.EnumMap;
import java.util.Map;
import android.content.SharedPreferences;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.DocumentsContract;
import android.provider.Settings;
import android.util.DisplayMetrics;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.function.IntConsumer;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Configuration front end for the native SDL engine.
 *
 * The launcher never rewrites game resources or fsgame.ltx. It stages only
 * OpenXRay-owned renderer data privately, verifies the installation's normal
 * _appdata_ directory is writable, and passes explicit choices to the engine.
 */
public final class LauncherActivity extends Activity {
    public static final String EXTRA_GAME_PATH = "org.openxray.extra.GAME_PATH";
    public static final String EXTRA_GAME_VARIANT = "org.openxray.extra.GAME_VARIANT";
    public static final String EXTRA_ADDITIONAL_ARGS = "org.openxray.extra.ADDITIONAL_ARGS";
    public static final String EXTRA_GAMEPAD_ENABLED = "org.openxray.extra.GAMEPAD_ENABLED";
    public static final String EXTRA_SPLASH_ENABLED = "org.openxray.extra.SPLASH_ENABLED";
    public static final String EXTRA_KEEP_SCREEN_ON = "org.openxray.extra.KEEP_SCREEN_ON";
    public static final String EXTRA_IMMERSIVE = "org.openxray.extra.IMMERSIVE";
    public static final String EXTRA_TOUCH_CONTROLS = "org.openxray.extra.TOUCH_CONTROLS";
    public static final String EXTRA_RENDERER_MODE = "org.openxray.extra.RENDERER_MODE";
    public static final String EXTRA_GRAPHICS_PRESET = "org.openxray.extra.GRAPHICS_PRESET";
    public static final String EXTRA_RENDER_WIDTH = "org.openxray.extra.RENDER_WIDTH";
    public static final String EXTRA_RENDER_HEIGHT = "org.openxray.extra.RENDER_HEIGHT";
    public static final String EXTRA_RENDER_OVERRIDE = "org.openxray.extra.RENDER_OVERRIDE";
    public static final String EXTRA_RENDER_SCALE = "org.openxray.extra.RENDER_SCALE";
    public static final String EXTRA_RENDER_AUTO = "org.openxray.extra.RENDER_AUTO";
    public static final String EXTRA_SHOW_FPS = "org.openxray.extra.SHOW_FPS";
    public static final String EXTRA_ROTATE_LANDSCAPE = "org.openxray.extra.ROTATE_LANDSCAPE";

    private static final String PREFS = "openxray_launcher";
    private static final String PREF_THEME = "launcher_theme";
    private static final String PREF_LAUNCHER_LANGUAGE = "launcher_language";
    private static final String PREF_GAME_LANGUAGE = "game_language_";
    private static final String PREF_GAME_PATH = "game_path";
    private static final String PREF_GAME_URI = "game_uri";
    private static final String PREF_GAME_PATH_PREFIX = "game_path_profile_";
    private static final String PREF_GAME_URI_PREFIX = "game_uri_profile_";
    private static final String PREF_GAME_VARIANT = "game_variant";
    private static final String PREF_CUSTOM_ARGS = "custom_args";
    private static final String PREF_GAMEPAD = "gamepad";
    private static final String PREF_SPLASH = "splash";
    private static final String PREF_KEEP_SCREEN_ON = "keep_screen_on";
    private static final String PREF_IMMERSIVE = "immersive";
    private static final String PREF_TOUCH_CONTROLS = "touch_controls";
    private static final String PREF_ACTIVE_PAGE = "active_page";
    private static final String PREF_RENDERER_MODE = "renderer_mode";
    private static final String PREF_GRAPHICS_PRESET = "graphics_preset";
    private static final String PREF_RENDER_RESOLUTION = "render_resolution";
    private static final int AUTO_START_PERCENT = 50;
    private static final String LEGACY_FSR3_FRAME_GENERATION = "fsr3_frame_generation";
    private static final String PREF_SHOW_FPS = "show_fps";
    private static final String PREF_ROTATE_LANDSCAPE = "rotate_landscape";

    public static final int RENDERER_AUTO = 0;
    public static final int RENDERER_GLES = 1;
    public static final int RENDERER_VULKAN = 2;

    private static final int PAGE_GAME = 0;
    private static final int PAGE_SETTINGS = 1;
    private static final int REQUEST_GAME_TREE = 1001;
    private static final int REQUEST_STORAGE_PERMISSIONS = 1002;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ExecutorService updateExecutor = Executors.newSingleThreadExecutor();
    private EditText gamePath;
    private EditText customArgs;
    private SettingChoice gameVariant;
    private SettingChoice rendererMode;
    private SettingChoice renderResolution;
    private SettingChoice graphicsPreset;
    private SettingChoice gameLanguage;
    private String[] gameLanguages = {""};
    private String inspectedLanguagePath;
    private final SettingChoice[] vulkanQuality = new SettingChoice[VulkanQualityOption.values().length];
    private CheckBox gamepadEnabled;
    private CheckBox splashEnabled;
    private CheckBox keepScreenOn;
    private CheckBox immersiveMode;
    private CheckBox touchControlsEnabled;
    private CheckBox showFps;
    private CheckBox rotateLandscape;
    private Button storageAccess;
    private TextView gameInspection;
    private TextView status;
    private TextView updateStatus;
    private Button launchButton;
    private Button stopButton;
    private Button updateButton;
    private Button[] tabButtons;
    private View[] pages;
    private SharedPreferences preferences;
    private int stopGeneration;
    private int activeGameVariant = 3;
    private int activePage = PAGE_GAME;
    private boolean darkTheme;
    private AppUpdater.Update pendingUpdate;
    private final ArrayList<RenderResolution> renderResolutions = new ArrayList<>();

    private static final class RenderResolution {
        final String id;
        final String label;
        final int width;
        final int height;
        final int percent;

        RenderResolution(String id, String label, int width, int height, int percent) {
            this.id = id;
            this.label = label;
            this.width = width;
            this.height = height;
            this.percent = percent;
        }

    }

    @SuppressWarnings("deprecation")
    static void hideSystemBars(Window window, boolean layoutBehindBars) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            if (layoutBehindBars && Build.VERSION.SDK_INT < 35)
                window.setDecorFitsSystemWindows(false);
            WindowInsetsController controller = window.getInsetsController();
            if (controller != null) {
                controller.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
                controller.hide(WindowInsets.Type.systemBars());
            }
        } else {
            int flags = View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                    | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY;
            if (layoutBehindBars)
                flags |= View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE;
            window.getDecorView().setSystemUiVisibility(flags);
        }
    }

    static Context localizedContext(Context context) {
        String language = context.getSharedPreferences(PREFS, MODE_PRIVATE)
                .getString(PREF_LAUNCHER_LANGUAGE, "ru");
        Locale locale = Locale.forLanguageTag(language.equals("en") ? "en" : "ru");
        Configuration configuration = new Configuration(context.getResources().getConfiguration());
        configuration.setLocale(locale);
        return context.createConfigurationContext(configuration);
    }

    @Override
    protected void attachBaseContext(Context base) {
        super.attachBaseContext(localizedContext(base));
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        preferences = getSharedPreferences(PREFS, MODE_PRIVATE);
        int theme = preferences.getInt(PREF_THEME, 0);
        darkTheme = theme == 0 || (theme == 2 && (getResources().getConfiguration().uiMode
                & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES);
        setTheme(darkTheme ? R.style.LauncherDarkTheme : R.style.LauncherTheme);
        super.onCreate(savedInstanceState);
        buildInterface();
        restorePreferences();
        refreshAccessStatus();
        refreshGameInspection();
        refreshRunningState();
        handler.post(this::showStorageAccessPromptIfNeeded);
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshAccessStatus();
        inspectedLanguagePath = null;
        refreshGameInspection();
        refreshRunningState();
        if (activePage == PAGE_SETTINGS)
            refreshSavedGraphics();
        if (pendingUpdate != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                && getPackageManager().canRequestPackageInstalls()) {
            AppUpdater.Update update = pendingUpdate;
            pendingUpdate = null;
            handler.post(() -> installUpdate(update));
        }
    }

    @Override
    protected void onPause() {
        savePreferences();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        updateExecutor.shutdownNow();
        super.onDestroy();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQUEST_GAME_TREE || resultCode != RESULT_OK || data == null || data.getData() == null)
            return;

        Uri treeUri = data.getData();
        final int takeFlags = data.getFlags()
                & (Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
        try {
            getContentResolver().takePersistableUriPermission(treeUri, takeFlags);
        } catch (SecurityException ignored) {
            // Some OEM document providers do not offer persistable grants.
        }

        String resolvedPath = resolvePrimaryStoragePath(treeUri);
        if (resolvedPath != null) {
            gamePath.setText(resolvedPath);
            preferences.edit().putString(PREF_GAME_PATH, resolvedPath)
                    .putString(profilePreference(PREF_GAME_PATH_PREFIX, activeGameVariant), resolvedPath)
                    .putString(PREF_GAME_URI, treeUri.toString())
                    .putString(profilePreference(PREF_GAME_URI_PREFIX, activeGameVariant), treeUri.toString())
                    .apply();
            setStatus(getString(R.string.picked_folder) + resolvedPath);
        } else {
            preferences.edit()
                    .putString(PREF_GAME_URI, treeUri.toString())
                    .putString(profilePreference(PREF_GAME_URI_PREFIX, activeGameVariant), treeUri.toString())
                    .apply();
            setStatus(getString(R.string.folder_uri)
                    + getString(R.string.enter_path));
        }
        refreshAccessStatus();
        refreshGameInspection();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != REQUEST_STORAGE_PERMISSIONS)
            return;

        refreshAccessStatus();
        setStatus(hasStorageAccess()
                ? getString(R.string.permission_granted)
                : getString(R.string.permission_denied));
    }

    private void buildInterface() {
        final int padding = dp(16);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int topPadding = dp(12);
        int bottomPadding = dp(10);
        root.setPadding(padding, topPadding, padding, bottomPadding);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.VANILLA_ICE_CREAM) {
            root.setOnApplyWindowInsetsListener((view, insets) -> {
                android.graphics.Insets safe = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                view.setPadding(padding + safe.left, topPadding + safe.top,
                        padding + safe.right, bottomPadding + safe.bottom);
                return insets;
            });
        }

        TextView title = new TextView(this);
        title.setText("OpenXRay Android");
        title.setTextSize(25);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        root.addView(title, matchWrap());

        TextView version = new TextView(this);
        version.setText(getString(R.string.version) + BuildConfig.VERSION_NAME + " · " + installedAbi());
        version.setTextSize(13);
        version.setPadding(0, 0, 0, dp(10));
        root.addView(version, matchWrap());

        LinearLayout tabs = new LinearLayout(this);
        tabs.setOrientation(LinearLayout.HORIZONTAL);
        tabButtons = new Button[2];
        for (int page = 0; page < tabButtons.length; ++page)
            tabButtons[page] = makeTab(getResources().getStringArray(R.array.tabs)[page], page);
        for (Button button : tabButtons)
            tabs.addView(button, new LinearLayout.LayoutParams(0, dp(48), 1));
        root.addView(tabs, matchWrap());

        pages = new View[] { buildGamePage(), buildSettingsPage() };
        for (View page : pages)
            root.addView(page, new LinearLayout.LayoutParams(-1, 0, 1));

        setContentView(root);
    }

    private Button makeTab(String label, int page) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setOnClickListener(view -> showPage(page));
        return button;
    }

    private View buildGamePage() {
        LinearLayout content = pageContent();
        gameVariant = new SettingChoice(R.string.game_profile, R.array.game_labels);
        gameVariant.onChoice = this::switchGameProfile;
        addSetting(content, gameVariant, 0, null);

        addSectionTitle(content, getString(R.string.game_installation));

        gamePath = new EditText(this);
        gamePath.setSingleLine(true);
        gamePath.setHint("/storage/emulated/0/STALKER");
        gamePath.setOnFocusChangeListener((view, focused) -> {
            if (!focused)
                refreshGameInspection();
        });
        content.addView(gamePath, matchWrap());

        LinearLayout pathActions = horizontalRow();
        pathActions.addView(actionButton(getString(R.string.choose_folder), view -> chooseGameFolder()), weightedButton());
        content.addView(pathActions, matchWrap());

        gameInspection = bodyText("");
        gameInspection.setTextIsSelectable(true);
        gameInspection.setPadding(dp(2), dp(6), dp(2), dp(10));
        content.addView(gameInspection, matchWrap());

        storageAccess = actionButton(getString(R.string.storage_access), view -> requestAllFilesAccess());
        content.addView(storageAccess, matchWrap());

        gameLanguage = new SettingChoice(R.string.game_language, 0);
        addSetting(content, gameLanguage, R.string.game_language_help, null);
        refreshGameLanguages();

        addSectionTitle(content, getString(R.string.launch));
        LinearLayout launchActions = horizontalRow();
        launchButton = actionButton(getString(R.string.start_game), view -> launchEngine());
        launchButton.setTextSize(17);
        launchActions.addView(launchButton, new LinearLayout.LayoutParams(0, dp(60), 1));
        stopButton = actionButton("■", view -> confirmStopEngine());
        stopButton.setContentDescription(getString(R.string.stop_engine));
        stopButton.setTextSize(18);
        stopButton.setTextColor(statusColor(0xffaa1919, 0xffffa697));
        LinearLayout.LayoutParams stopParams = new LinearLayout.LayoutParams(dp(58), dp(60));
        stopParams.setMarginStart(dp(6));
        launchActions.addView(stopButton, stopParams);
        content.addView(launchActions, matchWrap());
        status = bodyText("");
        status.setVisibility(View.GONE);
        status.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        status.setPadding(dp(2), dp(10), dp(2), dp(14));
        content.addView(status, matchWrap());
        return scrollPage(content);
    }

    private View buildSettingsPage() {
        LinearLayout content = pageContent();
        addSectionTitle(content, getString(R.string.appearance));
        SettingChoice interfaceLanguage = new SettingChoice(R.string.launcher_language, R.array.launcher_languages);
        interfaceLanguage.setSelection(preferences.getString(PREF_LAUNCHER_LANGUAGE, "ru").equals("en") ? 1 : 0);
        interfaceLanguage.onChoice = position -> {
            savePreferences();
            preferences.edit().putString(PREF_LAUNCHER_LANGUAGE, position == 1 ? "en" : "ru").apply();
            recreate();
        };
        addSetting(content, interfaceLanguage, 0, null);

        SettingChoice theme = new SettingChoice(R.string.launcher_theme, R.array.launcher_themes);
        theme.setSelection(preferences.getInt(PREF_THEME, 0));
        theme.onChoice = position -> {
            savePreferences();
            preferences.edit().putInt(PREF_THEME, position).apply();
            recreate();
        };
        addSetting(content, theme, 0, null);

        addSectionTitle(content, getString(R.string.graphics));
        rendererMode = new SettingChoice(R.string.renderer, R.array.renderer_labels);
        addSetting(content, rendererMode, R.string.renderer_help, null);
        graphicsPreset = new SettingChoice(R.string.graphics_preset, R.array.graphics_labels);
        graphicsPreset.onChoice = position -> {
            if (position == 0)
                return;
            for (VulkanQualityOption option : VulkanQualityOption.values()) {
                SettingChoice choice = vulkanQuality[option.ordinal()];
                if (option.supportsInheritedValues()
                        && option.value(choice.getSelectedItemPosition()) == VulkanQualityOption.GAME)
                    choice.setSelection(option.selection(VulkanQualityOption.PRESET));
            }
        };
        addSetting(content, graphicsPreset, R.string.graphics_preset_help, VulkanQualityOption.Impact.HIGH);

        buildRenderResolutionList();
        renderResolution = new SettingChoice(R.string.render_resolution, 0);
        String[] resolutionLabels = new String[renderResolutions.size()];
        for (int i = 0; i < resolutionLabels.length; i++)
            resolutionLabels[i] = renderResolutions.get(i).label;
        renderResolution.setOptions(resolutionLabels);
        addSetting(content, renderResolution, R.string.render_resolution_help, VulkanQualityOption.Impact.HIGH);
        content.addView(bodyText(getString(R.string.override_modes_help)), matchWrap());

        addVulkanSettings(content, R.string.lighting_settings,
                VulkanQualityOption.SUN_SHADOWS, VulkanQualityOption.POINT_SHADOWS, VulkanQualityOption.SPOT_SHADOWS,
                VulkanQualityOption.DETAIL_SHADOW_RADIUS, VulkanQualityOption.OCCLUSION, VulkanQualityOption.AO_QUALITY,
                VulkanQualityOption.VOLUMETRIC, VulkanQualityOption.RAY_SHADOWS, VulkanQualityOption.RTGI);
        addVulkanSettings(content, R.string.image_settings,
                VulkanQualityOption.VIEW_DISTANCE, VulkanQualityOption.GRASS,
                VulkanQualityOption.WATER_WAVES, VulkanQualityOption.DOF, VulkanQualityOption.BLOOM,
                VulkanQualityOption.MOTION_BLUR, VulkanQualityOption.ANTIALIASING, VulkanQualityOption.ANISOTROPY,
                VulkanQualityOption.HDR10);
        addVulkanSettings(content, R.string.optimization_settings,
                VulkanQualityOption.RENDER_PATH, VulkanQualityOption.UPSCALER,
                VulkanQualityOption.FRAME_GENERATION);
        SettingChoice upscaler = vulkanQuality[VulkanQualityOption.UPSCALER.ordinal()];
        SettingChoice generation = vulkanQuality[VulkanQualityOption.FRAME_GENERATION.ordinal()];
        generation.onChoice = position -> {
            if (VulkanQualityOption.FRAME_GENERATION.value(position) == 1)
                upscaler.setSelection(VulkanQualityOption.UPSCALER.selection(VulkanQualityOption.FSR));
        };
        upscaler.onChoice = position -> {
            if (VulkanQualityOption.UPSCALER.value(position) != VulkanQualityOption.FSR
                    && VulkanQualityOption.FRAME_GENERATION.value(generation.getSelectedItemPosition()) == 1)
                generation.setSelection(VulkanQualityOption.FRAME_GENERATION.selection(0));
        };

        addSectionTitle(content, getResources().getStringArray(R.array.settings_sections)[3]);
        gamepadEnabled = makeCheckBox(getString(R.string.gamepad), getString(R.string.gamepad_help));
        touchControlsEnabled = makeCheckBox(getString(R.string.touch),
                getString(R.string.touch_help)
                        + getString(R.string.touch_look));
        splashEnabled = makeCheckBox(getString(R.string.splash), getString(R.string.splash_help));
        keepScreenOn = makeCheckBox(getString(R.string.keep_awake),
                getString(R.string.keep_awake_help));
        immersiveMode = makeCheckBox(getString(R.string.immersive),
                getString(R.string.immersive_help));
        showFps = makeCheckBox(getString(R.string.show_fps), getString(R.string.show_fps_help));
        rotateLandscape = makeCheckBox(getString(R.string.rotate_landscape), getString(R.string.rotate_landscape_help));
        content.addView(gamepadEnabled, matchWrap());
        content.addView(touchControlsEnabled, matchWrap());
        content.addView(actionButton(getString(R.string.touch_edit),
            view -> startActivity(new Intent(this, TouchLayoutActivity.class))), matchWrap());
        content.addView(actionButton(getString(R.string.touch_sensitivity),
            view -> TouchLayoutActivity.showSensitivity(this)), matchWrap());
        content.addView(splashEnabled, matchWrap());
        content.addView(keepScreenOn, matchWrap());
        content.addView(immersiveMode, matchWrap());
        content.addView(showFps, matchWrap());
        content.addView(rotateLandscape, matchWrap());

        addSectionTitle(content, getResources().getStringArray(R.array.settings_sections)[4]);
        customArgs = new EditText(this);
        customArgs.setHint(getString(R.string.args_hint));
        customArgs.setInputType(android.text.InputType.TYPE_CLASS_TEXT
                | android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE | android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        customArgs.setMinLines(2);
        customArgs.setGravity(Gravity.TOP | Gravity.START);
        content.addView(customArgs, matchWrap());

        content.addView(actionButton(getString(R.string.save_settings), view -> {
            setStatus(getString(R.string.saved_settings));
            showPage(PAGE_GAME);
        }), new LinearLayout.LayoutParams(-1, dp(52)));
        content.addView(actionButton(getString(R.string.reset_settings), view -> confirmResetPreferences()),
                new LinearLayout.LayoutParams(-1, dp(52)));

        addSectionTitle(content, getString(R.string.updates));
        content.addView(bodyText(getString(R.string.updates_help)
                + getString(R.string.updates_integrity)), matchWrap());
        updateStatus = bodyText(getString(R.string.installed_version) + BuildConfig.VERSION_NAME + ".");
        content.addView(updateStatus, matchWrap());
        updateButton = actionButton(getString(R.string.check_updates), view -> checkForUpdates());
        content.addView(updateButton, new LinearLayout.LayoutParams(-1, dp(52)));
        return scrollPage(content);
    }

    private final class SettingChoice extends Button {
        private final int title;
        private String[] choices = {};
        private int selection;
        private IntConsumer onChoice;

        SettingChoice(int title, int array) {
            super(LauncherActivity.this);
            this.title = title;
            setAllCaps(false);
            setSingleLine(false);
            setMinHeight(dp(48));
            if (array != 0)
                setOptions(getResources().getStringArray(array));
            setOnClickListener(view -> {
                AlertDialog dialog = new AlertDialog.Builder(LauncherActivity.this)
                        .setTitle(title)
                        .setSingleChoiceItems(choices, selection, (picker, position) -> {
                            picker.dismiss();
                            if (position != selection) {
                                setSelection(position);
                                if (onChoice != null)
                                    onChoice.accept(position);
                            }
                        })
                        .setNegativeButton(R.string.cancel, null)
                        .show();
                // Keep the saved game value visible at the top even when a manual value is selected.
                dialog.getListView().setSelection(0);
            });
        }

        void setOptions(String[] choices) {
            this.choices = choices;
            setSelection(0);
        }

        void setSelection(int position) {
            selection = position >= 0 && position < choices.length ? position : 0;
            String selected = choices.length == 0 ? "" : choices[selection];
            setEnabled(choices.length > 1);
            setText(selected);
            setContentDescription(getString(R.string.setting_selection, getString(title), selected));
        }

        void setGameValue(String value) {
            choices[0] = gameValueLabel(value);
            setSelection(selection);
        }

        int getSelectedItemPosition() {
            return selection;
        }
    }

    private void addVulkanSettings(LinearLayout parent, int section, VulkanQualityOption... options) {
        addSectionTitle(parent, getString(section));
        for (VulkanQualityOption option : options) {
            SettingChoice choice = new SettingChoice(option.title, 0);
            choice.setOptions(option.labels(this));
            vulkanQuality[option.ordinal()] = choice;
            addSetting(parent, choice, option.description, option.impact);
        }
    }

    private void addSetting(LinearLayout parent, SettingChoice choice, int description,
                            VulkanQualityOption.Impact impact) {
        LinearLayout row = horizontalRow();
        row.setGravity(Gravity.CENTER_VERTICAL);
        TextView label = bodyText(getString(choice.title));
        label.setTextSize(15);
        label.setPadding(0, dp(8), dp(8), dp(8));
        row.addView(label, new LinearLayout.LayoutParams(0, -2, 1));
        row.addView(choice, new LinearLayout.LayoutParams(0, -2, 1));
        if (description != 0) {
            Button help = actionButton("?", view -> showSettingHelp(choice.title, description, impact));
            help.setContentDescription(getString(R.string.setting_help, getString(choice.title)));
            if (impact != null)
                help.setTextColor(impact.color(darkTheme));
            row.addView(help, new LinearLayout.LayoutParams(dp(48), dp(48)));
        }
        parent.addView(row, matchWrap());
        View divider = new View(this);
        TypedValue color = new TypedValue();
        getTheme().resolveAttribute(android.R.attr.listDivider, color, true);
        if (color.resourceId != 0)
            divider.setBackgroundResource(color.resourceId);
        parent.addView(divider, new LinearLayout.LayoutParams(-1, dp(1)));
    }

    private void showSettingHelp(int title, int description, VulkanQualityOption.Impact impact) {
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(24), dp(12), dp(24), dp(8));
        if (impact != null) {
            TextView rating = bodyText(getString(impact.label));
            rating.setTextColor(impact.color(darkTheme));
            rating.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
            rating.setPadding(0, 0, 0, dp(10));
            content.addView(rating, matchWrap());
        }
        content.addView(bodyText(getString(description)), matchWrap());
        if (impact != null) {
            TextView estimate = bodyText(getString(R.string.impact_estimate));
            estimate.setPadding(0, dp(10), 0, 0);
            content.addView(estimate, matchWrap());
        }
        ScrollView scroll = new ScrollView(this);
        scroll.addView(content);
        new AlertDialog.Builder(this).setTitle(title).setView(scroll)
                .setPositiveButton(android.R.string.ok, null).show();
    }

    private int statusColor(int light, int dark) {
        return darkTheme ? dark : light;
    }

    private String gameValueLabel(String label) {
        return getString(R.string.as_in_game_with_value,
                label == null ? getString(R.string.game_value_default) : label);
    }

    private Map<String, String> savedGameOptions() {
        String path = gamePath.getText().toString().trim();
        File root = new File(path);
        if (path.isEmpty() || !hasStorageAccess() || !root.isDirectory() || !root.canRead())
            return null;
        try {
            return LauncherGameConfig.savedOptions(root,
                    parseAdditionalArguments(customArgs.getText().toString()));
        } catch (IOException | IllegalArgumentException | SecurityException ignored) {
            return null;
        }
    }

    private void refreshSavedGraphics() {
        Map<String, String> values = savedGameOptions();
        for (VulkanQualityOption option : VulkanQualityOption.values()) {
            if (option.supportsInheritedValues())
                vulkanQuality[option.ordinal()].setGameValue(values == null
                        ? getString(R.string.game_config_unavailable) : option.savedLabel(this, values));
        }
        if (values == null) {
            String unavailable = getString(R.string.game_config_unavailable);
            graphicsPreset.setGameValue(unavailable);
            renderResolution.setGameValue(unavailable);
            return;
        }
        String preset = values.get("_preset");
        String presetLabel = null;
        String[] presetLabels = getResources().getStringArray(R.array.graphics_labels);
        for (int i = 1; i < OptionCatalog.GRAPHICS_PRESETS.length; i++) {
            if (OptionCatalog.GRAPHICS_PRESETS[i].equalsIgnoreCase(preset)) {
                presetLabel = presetLabels[i];
                break;
            }
        }
        graphicsPreset.setGameValue(presetLabel);
        String scale = values.get("r_vk_render_scale");
        if ("auto".equalsIgnoreCase(scale))
            scale = getString(R.string.automatic_resolution);
        renderResolution.setGameValue(scale);
    }

    private void refreshGameLanguages() {
        if (gameLanguage == null || gamePath == null)
            return;
        String path = gamePath.getText().toString().trim();
        boolean access = hasStorageAccess();
        String key = activeGameVariant + ":" + path + ":" + access;
        if (key.equals(inspectedLanguagePath))
            return;
        inspectedLanguagePath = key;
        String[] available = path.isEmpty() || !access ? new String[0] : GameLanguages.find(new File(path));
        gameLanguages = new String[available.length + 1];
        gameLanguages[0] = "";
        String[] labels = new String[gameLanguages.length];
        Locale locale = getResources().getConfiguration().getLocales().get(0);
        Map<String, String> values = customArgs == null ? null : savedGameOptions();
        String current = values == null ? null : values.get("g_language");
        String label = values == null ? getString(R.string.game_config_unavailable)
                : current != null && GameLanguages.validCode(current) ? GameLanguages.label(current, locale) : null;
        labels[0] = gameValueLabel(label);
        String saved = preferences.getString(PREF_GAME_LANGUAGE + activeGameVariant, "");
        int selected = 0;
        for (int i = 0; i < available.length; i++) {
            gameLanguages[i + 1] = available[i];
            labels[i + 1] = GameLanguages.label(available[i], locale);
            if (saved.equals(available[i]))
                selected = i + 1;
        }
        gameLanguage.setOptions(labels);
        gameLanguage.setSelection(selected);
    }

    private String selectedGameLanguage() {
        int position = gameLanguage.getSelectedItemPosition();
        return position >= 0 && position < gameLanguages.length ? gameLanguages[position] : "";
    }

    private String installedAbi() {
        String abi = new File(getApplicationInfo().nativeLibraryDir).getName();
        if ("arm64".equals(abi))
            return "arm64-v8a";
        if ("arm".equals(abi))
            return "armeabi-v7a";
        return abi;
    }

    private void checkForUpdates() {
        String abi = installedAbi();
        if ("x86".equals(abi) || "x86_64".equals(abi)) {
            setUpdateStatus(getString(R.string.nightly_unavailable));
            return;
        }
        if (!android.os.Process.is64Bit() && Arrays.asList(Build.SUPPORTED_64_BIT_ABIS).contains("arm64-v8a")) {
            new AlertDialog.Builder(this)
                    .setTitle(R.string.check_updates)
                    .setMessage(R.string.update_arm64_choice)
                    .setPositiveButton("ARM64", (dialog, which) -> checkForUpdates("arm64"))
                    .setNegativeButton("ARMv7", (dialog, which) -> checkForUpdates("armv7"))
                    .setNeutralButton(android.R.string.cancel, null)
                    .show();
            return;
        }
        checkForUpdates(android.os.Process.is64Bit() ? "arm64" : "armv7");
    }

    private void checkForUpdates(String arch) {
        if (updateButton != null)
            updateButton.setEnabled(false);
        setUpdateStatus(getString(R.string.checking_updates));
        updateExecutor.execute(() -> {
            AppUpdater.Update update = null;
            String error = null;
            try {
                update = AppUpdater.checkForUpdate(this, BuildConfig.VERSION_CODE, arch);
            } catch (IOException exception) {
                error = exception.getMessage();
            }

            final AppUpdater.Update availableUpdate = update;
            final String checkError = error;
            handler.post(() -> {
                if (isFinishing())
                    return;
                if (updateButton != null)
                    updateButton.setEnabled(true);
                if (checkError != null) {
                    setUpdateStatus(getString(R.string.check_updates_failed) + checkError);
                    return;
                }
                if (availableUpdate == null) {
                    setUpdateStatus(getString(R.string.no_update));
                    return;
                }

                String message = getString(R.string.available_version) + availableUpdate.versionName + ".\n\n"
                        + (availableUpdate.releaseNotes.isEmpty()
                                ? getString(R.string.package_verification)
                                : availableUpdate.releaseNotes);
                new AlertDialog.Builder(this)
                        .setTitle(getString(R.string.update_available))
                        .setMessage(message)
                        .setPositiveButton(getString(R.string.install), (dialog, which) -> installUpdate(availableUpdate))
                        .setNegativeButton(getString(R.string.later), (dialog, which) ->
                                setUpdateStatus(getString(R.string.available_version) + availableUpdate.versionName + "."))
                        .show();
            });
        });
    }

    private void installUpdate(AppUpdater.Update update) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                && !getPackageManager().canRequestPackageInstalls()) {
            pendingUpdate = update;
            try {
                Intent settingsIntent = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                        Uri.parse("package:" + getPackageName()));
                startActivity(settingsIntent);
                setUpdateStatus(getString(R.string.allow_install));
            } catch (ActivityNotFoundException error) {
                pendingUpdate = null;
                setUpdateStatus(getString(R.string.install_permission_failed));
            }
            return;
        }

        pendingUpdate = null;
        if (updateButton != null)
            updateButton.setEnabled(false);
        setUpdateStatus(getString(R.string.downloading_update) + update.versionName + "…");
        updateExecutor.execute(() -> {
            File apk = null;
            String error = null;
            try {
                apk = AppUpdater.download(this, update);
                installDownloadedApk(apk);
            } catch (IOException | RuntimeException exception) {
                error = exception.getMessage();
            }

            final String installError = error;
            handler.post(() -> {
                if (isFinishing())
                    return;
                if (updateButton != null)
                    updateButton.setEnabled(true);
                if (installError != null) {
                    setUpdateStatus(getString(R.string.update_install_failed) + installError);
                } else {
                    setUpdateStatus(getString(R.string.apk_version) + update.versionName
                            + getString(R.string.verify_complete));
                }
            });
        });
    }

    private void installDownloadedApk(File apk) throws IOException {
        PackageInstaller installer = getPackageManager().getPackageInstaller();
        PackageInstaller.SessionParams parameters = new PackageInstaller.SessionParams(
                PackageInstaller.SessionParams.MODE_FULL_INSTALL);
        parameters.setAppPackageName(getPackageName());
        parameters.setSize(apk.length());

        int sessionId = installer.createSession(parameters);
        PackageInstaller.Session session = installer.openSession(sessionId);
        try {
            try (InputStream input = new FileInputStream(apk);
                    OutputStream output = session.openWrite("openxray-update.apk", 0, apk.length())) {
                byte[] buffer = new byte[32 * 1024];
                int count;
                while ((count = input.read(buffer)) != -1)
                    output.write(buffer, 0, count);
                session.fsync(output);
            }

            Intent statusIntent = new Intent(this, UpdateInstallReceiver.class)
                    .setAction(UpdateInstallReceiver.ACTION_INSTALL_STATUS);
            PendingIntent statusPendingIntent = PendingIntent.getBroadcast(this, sessionId, statusIntent,
                    PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE);
            session.commit(statusPendingIntent.getIntentSender());
        } catch (IOException | RuntimeException error) {
            session.abandon();
            throw error;
        } finally {
            session.close();
        }
    }

    private void setUpdateStatus(String message) {
        if (updateStatus != null)
            updateStatus.setText(message);
    }

    private LinearLayout pageContent() {
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(0, dp(8), 0, dp(16));
        return content;
    }

    private View scrollPage(LinearLayout content) {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.addView(content, new ScrollView.LayoutParams(-1, -2));
        return scroll;
    }

    private LinearLayout horizontalRow() {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        return row;
    }

    private Button actionButton(String text, View.OnClickListener listener) {
        Button button = new Button(this);
        button.setText(text);
        button.setAllCaps(false);
        button.setOnClickListener(listener);
        return button;
    }

    private CheckBox makeCheckBox(String title, String description) {
        CheckBox checkBox = new CheckBox(this);
        checkBox.setText(title + "\n" + description);
        checkBox.setPadding(0, dp(5), 0, dp(5));
        return checkBox;
    }

    private TextView bodyText(String value) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(14);
        view.setLineSpacing(0, 1.08f);
        return view;
    }

    private void addSectionTitle(LinearLayout parent, String value) {
        TextView title = new TextView(this);
        title.setText(value);
        title.setTextSize(18);
        title.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        title.setPadding(0, dp(14), 0, dp(7));
        parent.addView(title, matchWrap());
    }

    private void restorePreferences() {
        inspectedLanguagePath = null;
        int restoredVariant = clampVariant(preferences.getInt(PREF_GAME_VARIANT, 3));
        activeGameVariant = restoredVariant;
        gameVariant.setSelection(restoredVariant);
        String legacyPath = preferences.getString(PREF_GAME_PATH, "/storage/emulated/0/STALKER");
        gamePath.setText(preferences.getString(
                profilePreference(PREF_GAME_PATH_PREFIX, restoredVariant), legacyPath));
        customArgs.setText(preferences.getString(PREF_CUSTOM_ARGS, ""));
        gamepadEnabled.setChecked(preferences.getBoolean(PREF_GAMEPAD, false));
        touchControlsEnabled.setChecked(preferences.getBoolean(PREF_TOUCH_CONTROLS, true));
        splashEnabled.setChecked(preferences.getBoolean(PREF_SPLASH, false));
        keepScreenOn.setChecked(preferences.getBoolean(PREF_KEEP_SCREEN_ON, true));
        immersiveMode.setChecked(preferences.getBoolean(PREF_IMMERSIVE, true));
        rendererMode.setSelection(clampRendererMode(preferences.getInt(PREF_RENDERER_MODE, RENDERER_VULKAN)));
        int preset = preferences.getInt(PREF_GRAPHICS_PRESET, 0);
        graphicsPreset.setSelection(preset >= 0 && preset < OptionCatalog.GRAPHICS_PRESETS.length ? preset : 0);
        for (VulkanQualityOption option : VulkanQualityOption.values()) {
            int fallback = option == VulkanQualityOption.FRAME_GENERATION
                    && preferences.getBoolean(LEGACY_FSR3_FRAME_GENERATION, false) ? 1
                    : option.supportsInheritedValues() ? VulkanQualityOption.PRESET : VulkanQualityOption.GAME;
            if (option == VulkanQualityOption.POINT_SHADOWS || option == VulkanQualityOption.SPOT_SHADOWS)
                fallback = preferences.getInt("vulkan_quality_local-shadows", fallback);
            vulkanQuality[option.ordinal()].setSelection(option.selection(preferences.getInt(option.preference(), fallback)));
        }
        SettingChoice generation = vulkanQuality[VulkanQualityOption.FRAME_GENERATION.ordinal()];
        if (VulkanQualityOption.FRAME_GENERATION.value(generation.getSelectedItemPosition()) == 1)
            vulkanQuality[VulkanQualityOption.UPSCALER.ordinal()].setSelection(VulkanQualityOption.UPSCALER.selection(VulkanQualityOption.FSR));
        selectStoredResolution(preferences.getString(PREF_RENDER_RESOLUTION, "auto"));
        showFps.setChecked(preferences.getBoolean(PREF_SHOW_FPS, false));
        rotateLandscape.setChecked(preferences.getBoolean(PREF_ROTATE_LANDSCAPE, false));
        refreshGameLanguages();
        showPage(preferences.getInt(PREF_ACTIVE_PAGE, PAGE_GAME));
    }

    private void savePreferences() {
        if (preferences == null || gamePath == null)
            return;
        SharedPreferences.Editor editor = preferences.edit()
                .putString(PREF_GAME_PATH, gamePath.getText().toString().trim())
                .putString(profilePreference(PREF_GAME_PATH_PREFIX, activeGameVariant),
                        gamePath.getText().toString().trim())
                .putString(PREF_CUSTOM_ARGS, customArgs.getText().toString())
                .putInt(PREF_GAME_VARIANT, activeGameVariant)
                .putString(PREF_GAME_LANGUAGE + activeGameVariant, selectedGameLanguage())
                .putBoolean(PREF_GAMEPAD, gamepadEnabled.isChecked())
                .putBoolean(PREF_TOUCH_CONTROLS, touchControlsEnabled.isChecked())
                .putBoolean(PREF_SPLASH, splashEnabled.isChecked())
                .putBoolean(PREF_KEEP_SCREEN_ON, keepScreenOn.isChecked())
                .putBoolean(PREF_IMMERSIVE, immersiveMode.isChecked())
                .putInt(PREF_RENDERER_MODE, rendererMode.getSelectedItemPosition())
                .putInt(PREF_GRAPHICS_PRESET, graphicsPreset.getSelectedItemPosition())
                .putString(PREF_RENDER_RESOLUTION, selectedRenderResolution().id)
                .putBoolean(PREF_SHOW_FPS, showFps.isChecked())
                .putBoolean(PREF_ROTATE_LANDSCAPE, rotateLandscape.isChecked())
                .putInt(PREF_ACTIVE_PAGE, activePage);
        for (VulkanQualityOption option : VulkanQualityOption.values())
            editor.putInt(option.preference(), option.value(vulkanQuality[option.ordinal()].getSelectedItemPosition()));
        editor.apply();
    }

    private int clampVariant(int value) {
        return value >= 0 && value < getResources().getStringArray(R.array.game_labels).length ? value : 3;
    }

    private int clampRendererMode(int value) {
        return value >= 0 && value < getResources().getStringArray(R.array.renderer_labels).length ? value : RENDERER_AUTO;
    }

    @SuppressWarnings("deprecation")
    private DisplayMetrics legacyDisplayMetrics() {
        DisplayMetrics metrics = new DisplayMetrics();
        getWindowManager().getDefaultDisplay().getRealMetrics(metrics);
        return metrics;
    }

    private void buildRenderResolutionList() {
        renderResolutions.clear();
        final int nativeWidth;
        final int nativeHeight;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Rect bounds = getWindowManager().getMaximumWindowMetrics().getBounds();
            nativeWidth = Math.max(bounds.width(), bounds.height());
            nativeHeight = Math.min(bounds.width(), bounds.height());
        } else {
            DisplayMetrics metrics = legacyDisplayMetrics();
            nativeWidth = Math.max(metrics.widthPixels, metrics.heightPixels);
            nativeHeight = Math.min(metrics.widthPixels, metrics.heightPixels);
        }

        renderResolutions.add(new RenderResolution("game", getString(R.string.as_in_game), 0, 0, 0));
        renderResolutions.add(new RenderResolution("preset", getString(R.string.as_in_preset), 0, 0, 0));
        renderResolutions.add(new RenderResolution("auto", getString(R.string.auto_start_resolution, AUTO_START_PERCENT),
                scaledDimension(nativeWidth, AUTO_START_PERCENT), scaledDimension(nativeHeight, AUTO_START_PERCENT),
                AUTO_START_PERCENT));
        renderResolutions.add(new RenderResolution("640x480", "640 × 480", 640, 480, 0));
        for (int percent : new int[]{40, 50, 67, 75, 100}) {
            int width = scaledDimension(nativeWidth, percent);
            int height = scaledDimension(nativeHeight, percent);
            String id = percent == 100 ? "native" : "scale-" + percent;
            renderResolutions.add(new RenderResolution(id,
                    getString(R.string.resolution_percent, percent, width, height), width, height, percent));
        }
    }

    private int scaledDimension(int nativePixels, int percent) {
        // Match android_scaled_dimension for the engine's full-screen surface.
        int scaled = (int) ((nativePixels * (long) percent + 50) / 100);
        return percent == 100 ? nativePixels : Math.min(nativePixels, Math.max(320, scaled & ~1));
    }

    private void selectStoredResolution(String id) {
        for (int index = 0; index < renderResolutions.size(); ++index) {
            if (renderResolutions.get(index).id.equals(id)) {
                renderResolution.setSelection(index);
                return;
            }
        }
        renderResolution.setSelection(0);
    }

    private RenderResolution selectedRenderResolution() {
        int index = renderResolution != null ? renderResolution.getSelectedItemPosition() : 0;
        if (index < 0 || index >= renderResolutions.size())
            index = 0;
        return renderResolutions.get(index);
    }

    private String profilePreference(String prefix, int variant) {
        return prefix + clampVariant(variant);
    }

    private String profileName(int variant) {
        return getResources().getStringArray(R.array.game_names)[clampVariant(variant)];
    }

    private void switchGameProfile(int requestedVariant) {
        int nextVariant = clampVariant(requestedVariant);
        if (nextVariant == activeGameVariant)
            return;

        preferences.edit()
                .putString(profilePreference(PREF_GAME_PATH_PREFIX, activeGameVariant),
                        gamePath.getText().toString().trim())
                .putString(PREF_GAME_LANGUAGE + activeGameVariant, selectedGameLanguage())
                .putInt(PREF_GAME_VARIANT, nextVariant)
                .apply();
        activeGameVariant = nextVariant;
        gamePath.setText(preferences.getString(
                profilePreference(PREF_GAME_PATH_PREFIX, nextVariant), ""));
        refreshGameInspection();
        setStatus(getString(R.string.selected_profile) + profileName(nextVariant) + ".");
    }

    private void confirmResetPreferences() {
        new AlertDialog.Builder(this)
                .setTitle(getString(R.string.confirm_reset))
                .setMessage(getString(R.string.reset_scope)
                        + getString(R.string.reset_scope_files))
                .setPositiveButton(getString(R.string.reset), (dialog, which) -> {
                    preferences.edit().clear().apply();
                    restorePreferences();
                    recreate();
                })
                .setNegativeButton(getString(R.string.cancel), null)
                .show();
    }

    private void showPage(int requestedPage) {
        int page = requestedPage >= PAGE_GAME && requestedPage <= PAGE_SETTINGS
                ? requestedPage : PAGE_GAME;
        boolean leavingSettings = activePage == PAGE_SETTINGS && page != PAGE_SETTINGS;
        activePage = page;
        if (leavingSettings)
            savePreferences();
        if (pages == null)
            return;
        if (page == PAGE_SETTINGS)
            refreshSavedGraphics();
        for (int index = 0; index < pages.length; ++index) {
            boolean selected = index == page;
            pages[index].setVisibility(selected ? View.VISIBLE : View.GONE);
            tabButtons[index].setEnabled(!selected);
            tabButtons[index].setTypeface(Typeface.DEFAULT,
                    selected ? Typeface.BOLD : Typeface.NORMAL);
        }
    }

    private void chooseGameFolder() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION
                | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION);
        try {
            startActivityForResult(intent, REQUEST_GAME_TREE);
        } catch (ActivityNotFoundException error) {
            setStatus(getString(R.string.no_folder_picker) + error.getMessage());
        }
    }

    private void requestAllFilesAccess() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M
                && Build.VERSION.SDK_INT < Build.VERSION_CODES.R
                && requestLegacyStoragePermissions()) {
            return;
        }

        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            setStatus(getString(R.string.no_storage_permission_needed));
            return;
        }
        if (Environment.isExternalStorageManager()) {
            setStatus(getString(R.string.storage_already_granted));
            return;
        }

        try {
            Intent intent = new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:" + getPackageName()));
            startActivity(intent);
        } catch (SecurityException | ActivityNotFoundException error) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            } catch (SecurityException | ActivityNotFoundException fallbackError) {
                setStatus(getString(R.string.storage_settings_failed)
                        + fallbackError.getMessage());
            }
        }
    }

    private boolean requestLegacyStoragePermissions() {
        ArrayList<String> missing = new ArrayList<>();
        if (checkSelfPermission(android.Manifest.permission.READ_EXTERNAL_STORAGE)
                != android.content.pm.PackageManager.PERMISSION_GRANTED)
            missing.add(android.Manifest.permission.READ_EXTERNAL_STORAGE);
        if (checkSelfPermission(android.Manifest.permission.WRITE_EXTERNAL_STORAGE)
                != android.content.pm.PackageManager.PERMISSION_GRANTED)
            missing.add(android.Manifest.permission.WRITE_EXTERNAL_STORAGE);
        if (missing.isEmpty())
            return false;
        requestPermissions(missing.toArray(new String[0]), REQUEST_STORAGE_PERMISSIONS);
        return true;
    }

    private void showStorageAccessPromptIfNeeded() {
        if (hasStorageAccess())
            return;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            new AlertDialog.Builder(this)
                    .setTitle(getString(R.string.storage_needed))
                    .setMessage(getString(R.string.storage_help)
                            + getString(R.string.storage_help_android))
                    .setPositiveButton(getString(R.string.open_settings), (dialog, which) -> requestAllFilesAccess())
                    .setNegativeButton(getString(R.string.later), (dialog, which) ->
                            setStatus(getString(R.string.storage_pending)))
                    .show();
        } else {
            requestAllFilesAccess();
        }
    }

    private boolean hasStorageAccess() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R)
            return Environment.isExternalStorageManager();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M)
            return checkSelfPermission(android.Manifest.permission.READ_EXTERNAL_STORAGE)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED
                    && checkSelfPermission(android.Manifest.permission.WRITE_EXTERNAL_STORAGE)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED;
        return true;
    }

    private void launchEngine() {
        ++stopGeneration; // Cancel pending retries before any new launch or reattach.
        if (isEngineProcessRunning()) {
            setStatus(getString(R.string.bringing_game_forward));
            Intent resume = new Intent(this, XRayActivity.class);
            resume.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT | Intent.FLAG_ACTIVITY_SINGLE_TOP);
            try {
                startActivity(resume);
            } catch (RuntimeException error) {
                setStatus(getString(R.string.resume_failed) + error.getMessage());
            }
            return;
        }
        if (!prepareEngineLaunch())
            return;

        String[] additionalArgs;
        try {
            additionalArgs = parseAdditionalArguments(customArgs.getText().toString());
        } catch (IllegalArgumentException error) {
            setStatus(getString(R.string.invalid_args) + error.getMessage());
            showPage(PAGE_SETTINGS);
            return;
        }

        savePreferences();
        String selectedPath = gamePath.getText().toString().trim();
        String preset = OptionCatalog.value(OptionCatalog.GRAPHICS_PRESETS, graphicsPreset.getSelectedItemPosition(), 0);
        Map<VulkanQualityOption, Integer> settings = new EnumMap<>(VulkanQualityOption.class);
        if (rendererMode.getSelectedItemPosition() != RENDERER_GLES)
            for (VulkanQualityOption option : VulkanQualityOption.values())
                settings.put(option, option.value(vulkanQuality[option.ordinal()].getSelectedItemPosition()));
        try {
            additionalArgs = LauncherGameConfig.prepare(new File(selectedPath), activeGameVariant,
                    rendererMode.getSelectedItemPosition() == RENDERER_GLES ? "" : preset,
                    selectedGameLanguage(), settings, additionalArgs);
        } catch (IOException | IllegalArgumentException error) {
            setStatus(getString(R.string.launch_config_failed, error.getMessage()));
            return;
        }

        Intent intent = createEngineIntent();
        intent.putExtra(EXTRA_ADDITIONAL_ARGS, additionalArgs);
        setStatus(getString(R.string.starting_openxray)
                + OptionCatalog.value(getResources().getStringArray(R.array.renderer_labels),
                        clampRendererMode(rendererMode.getSelectedItemPosition()), 0));
        try {
            startActivity(intent);
        } catch (RuntimeException error) {
            setStatus(getString(R.string.engine_start_failed) + error.getMessage());
            Toast.makeText(this, getString(R.string.openxray_start_failed), Toast.LENGTH_LONG).show();
        }
    }

    private Intent createEngineIntent() {
        Intent intent = new Intent(this, XRayActivity.class);
        intent.putExtra(EXTRA_GAMEPAD_ENABLED, gamepadEnabled.isChecked());
        intent.putExtra(EXTRA_TOUCH_CONTROLS, touchControlsEnabled.isChecked());
        intent.putExtra(EXTRA_SPLASH_ENABLED, splashEnabled.isChecked());
        intent.putExtra(EXTRA_KEEP_SCREEN_ON, keepScreenOn.isChecked());
        intent.putExtra(EXTRA_IMMERSIVE, immersiveMode.isChecked());
        intent.putExtra(EXTRA_RENDERER_MODE,
                clampRendererMode(rendererMode.getSelectedItemPosition()));
        RenderResolution resolution = selectedRenderResolution();
        intent.putExtra(EXTRA_RENDER_OVERRIDE, resolution.width > 0 && resolution.height > 0);
        intent.putExtra(EXTRA_RENDER_SCALE, resolution.percent);
        intent.putExtra(EXTRA_RENDER_WIDTH, resolution.width);
        intent.putExtra(EXTRA_RENDER_HEIGHT, resolution.height);
        intent.putExtra(EXTRA_RENDER_AUTO, resolution.id.equals("auto"));
        intent.putExtra(EXTRA_GRAPHICS_PRESET, graphicsPreset.getSelectedItemPosition());
        intent.putExtra(EXTRA_SHOW_FPS, showFps.isChecked());
        intent.putExtra(EXTRA_ROTATE_LANDSCAPE, rotateLandscape.isChecked());
        intent.putExtra(EXTRA_GAME_PATH, gamePath.getText().toString().trim());
        intent.putExtra(EXTRA_GAME_VARIANT, activeGameVariant);

        return intent;
    }

    private String[] parseAdditionalArguments(String commandLine) {
        ArrayList<String> result = new ArrayList<>();
        StringBuilder token = new StringBuilder();
        char quote = 0;
        boolean escaped = false;
        boolean tokenStarted = false;

        for (int index = 0; index < commandLine.length(); ++index) {
            char current = commandLine.charAt(index);
            if (escaped) {
                token.append(current);
                escaped = false;
                tokenStarted = true;
                continue;
            }
            if (current == '\\') {
                escaped = true;
                tokenStarted = true;
                continue;
            }
            if (quote != 0) {
                if (current == quote)
                    quote = 0;
                else
                    token.append(current);
                tokenStarted = true;
                continue;
            }
            if (current == '\'' || current == '"') {
                quote = current;
                tokenStarted = true;
                continue;
            }
            if (Character.isWhitespace(current)) {
                if (tokenStarted) {
                    addCheckedArgument(result, token.toString());
                    token.setLength(0);
                    tokenStarted = false;
                }
                continue;
            }
            token.append(current);
            tokenStarted = true;
        }

        if (escaped)
            throw new IllegalArgumentException(getString(R.string.dangling_escape));
        if (quote != 0)
            throw new IllegalArgumentException(getString(R.string.unclosed_quote));
        if (tokenStarted)
            addCheckedArgument(result, token.toString());
        return result.toArray(new String[0]);
    }

    private void addCheckedArgument(List<String> target, String argument) {
        String normalized = argument.toLowerCase(Locale.US);
        if (normalized.equals("-android-game-root-hex")
                || normalized.equals("-renderer-smoke")
                || normalized.equals("-renderer-vulkan-smoke")
                || normalized.equals("-renderer-auto")
                || normalized.equals("-renderer-gles")
                || normalized.equals("-renderer-vulkan")
                || normalized.equals("-android-render-width")
                || normalized.equals("-android-render-height")
                || normalized.equals("-android-render-scale")
                || normalized.equals("-android-render-auto")
                || normalized.equals("-android-mobile-preset")
                || normalized.startsWith("-android-vk-")
                || normalized.equals("-android-show-fps")
                || normalized.equals("-android-hide-fps")
                || normalized.equals("-headless-smoke")
                || normalized.equals("-nogame")
                || normalized.equals("-soc")
                || normalized.equals("-shoc")
                || normalized.equals("-cs")
                || normalized.equals("-cop")) {
            throw new IllegalArgumentException(getString(R.string.reserved_arg) + argument);
        }
        target.add(argument);
    }

    private boolean prepareEngineLaunch() {
        if (!hasStorageAccess()) {
            setStatus(getString(R.string.grant_access_first));
            return false;
        }

        try {
            String selectedPath = gamePath.getText().toString().trim();
            if (selectedPath.isEmpty()) {
                setStatus(getString(R.string.missing_game_path));
                return false;
            }
            File root = new File(selectedPath);
            if (!root.isDirectory() || !root.canRead()) {
                setStatus(getString(R.string.unreadable_game_path));
                refreshGameInspection();
                return false;
            }
            try {
                prepareWritableAppData(root);
            } catch (IOException | SecurityException error) {
                setStatus(getString(R.string.unwritable_game_path) + error.getMessage());
                showPage(PAGE_GAME);
                return false;
            }
            if (!prepareBundledEngineData()) {
                setStatus(getString(R.string.renderer_data_failed));
                return false;
            }

            return true;
        } catch (IOException | SecurityException error) {
            setStatus(getString(R.string.engine_data_failed) + error.getMessage());
            return false;
        }
    }

    private void prepareWritableAppData(File gameRoot) throws IOException {
        File appData = new File(gameRoot, "_appdata_");
        ensureDirectory(appData);
        File saves = new File(appData, "savedgames");
        File screenshots = new File(appData, "screenshots");
        File logs = new File(appData, "logs");
        ensureDirectory(saves);
        ensureDirectory(screenshots);
        ensureDirectory(logs);

        probeWritableDirectory(appData);
        probeWritableDirectory(saves);
        probeWritableDirectory(screenshots);
        probeWritableDirectory(logs);

    }

    private void probeWritableDirectory(File directory) throws IOException {
        File probe = File.createTempFile(".openxray-write-test-", ".tmp", directory);
        boolean deleted = false;
        try (FileOutputStream output = new FileOutputStream(probe, false)) {
            output.write("OpenXRay Android write test\n".getBytes(StandardCharsets.UTF_8));
            output.flush();
        } finally {
            deleted = !probe.exists() || probe.delete();
        }
        if (!deleted)
            throw new IOException(getString(R.string.probe_remove_failed) + probe.getAbsolutePath());
    }

    private void ensureDirectory(File directory) throws IOException {
        if (directory.isDirectory())
            return;
        if (directory.exists())
            throw new IOException(directory.getAbsolutePath() + getString(R.string.path_is_file));
        if (!directory.mkdirs() && !directory.isDirectory())
            throw new IOException(getString(R.string.path_create_failed) + directory.getAbsolutePath());
    }

    private boolean prepareBundledEngineData() throws IOException {
        File privateRoot = new File(getFilesDir(), "openxray");
        File destination = new File(privateRoot, "engine-gamedata");
        File marker = new File(privateRoot, "engine-data.version");
        // VERSION_CODE can remain the same across builds. The bundled
        // shaders can change between builds, so use the payload's fingerprint.
        String desiredVersion;
        try (InputStream input = getAssets().open("gamedata/openxray-bundle.sha256")) {
            byte[] bytes = new byte[65];
            int length = 0;
            while (length < bytes.length) {
                int count = input.read(bytes, length, bytes.length - length);
                if (count < 0)
                    break;
                length += count;
            }
            desiredVersion = new String(bytes, 0, length, StandardCharsets.US_ASCII);
            if (length != 64 || !desiredVersion.matches("[0-9a-f]{64}") || input.read() != -1)
                throw new IOException("invalid bundled engine data fingerprint");
        }

        if (desiredVersion.equals(readSmallTextFile(marker))
                && desiredVersion.equals(readSmallTextFile(new File(destination, "openxray-bundle.sha256")))
                && isCompleteEngineData(destination)) {

            return true;
        }
        if (!privateRoot.exists() && !privateRoot.mkdirs())
            throw new IOException("cannot create " + privateRoot);

        File staging = new File(privateRoot, "engine-gamedata.new");
        File backup = new File(privateRoot, "engine-gamedata.old");
        deleteRecursively(staging);
        deleteRecursively(backup);
        copyBundledAssetTree("gamedata", staging);
        if (!isCompleteEngineData(staging)) {
            deleteRecursively(staging);

            return false;
        }

        boolean hadDestination = destination.exists();
        if (hadDestination && !destination.renameTo(backup)) {
            deleteRecursively(staging);
            throw new IOException("cannot replace " + destination);
        }
        if (!staging.renameTo(destination)) {
            if (hadDestination)
                backup.renameTo(destination);
            throw new IOException("cannot activate staged engine data");
        }
        deleteRecursively(backup);
        writeSmallTextFileAtomically(marker, desiredVersion);

        return true;
    }

    private boolean isCompleteEngineData(File directory) {
        File configs = new File(directory, "configs");
        File shaders = new File(directory, "shaders");
        return configs.isDirectory() && shaders.isDirectory()
                && hasDirectoryEntries(configs) && hasDirectoryEntries(shaders);
    }

    private boolean hasDirectoryEntries(File directory) {
        File[] entries = directory.listFiles();
        return entries != null && entries.length != 0;
    }

    private void copyBundledAssetTree(String assetPath, File destination) throws IOException {
        String[] children = getAssets().list(assetPath);
        if (children == null || children.length == 0) {
            File parent = destination.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs())
                throw new IOException("cannot create " + parent);
            try (InputStream input = getAssets().open(assetPath);
                 OutputStream output = new FileOutputStream(destination)) {
                byte[] buffer = new byte[8192];
                int count;
                while ((count = input.read(buffer)) != -1)
                    output.write(buffer, 0, count);
            }
            return;
        }
        if (!destination.exists() && !destination.mkdirs())
            throw new IOException("cannot create " + destination);
        for (String child : children)
            copyBundledAssetTree(assetPath + "/" + child, new File(destination, child));
    }

    private void deleteRecursively(File target) throws IOException {
        if (!target.exists())
            return;
        if (target.isDirectory()) {
            File[] children = target.listFiles();
            if (children == null)
                throw new IOException("cannot list " + target);
            for (File child : children)
                deleteRecursively(child);
        }
        if (!target.delete())
            throw new IOException("cannot delete " + target);
    }

    private String readSmallTextFile(File file) {
        if (!file.isFile() || file.length() > 128)
            return "";
        try (FileInputStream input = new FileInputStream(file)) {
            byte[] bytes = new byte[(int) file.length()];
            int count = input.read(bytes);
            return count > 0 ? new String(bytes, 0, count, StandardCharsets.UTF_8).trim() : "";
        } catch (IOException | SecurityException ignored) {
            return "";
        }
    }

    private void writeSmallTextFileAtomically(File file, String value) throws IOException {
        File temporary = new File(file.getParentFile(), file.getName() + ".new");
        try (FileOutputStream output = new FileOutputStream(temporary)) {
            output.write(value.getBytes(StandardCharsets.UTF_8));
            output.getFD().sync();
        }
        if (file.exists() && !file.delete())
            throw new IOException("cannot replace " + file);
        if (!temporary.renameTo(file))
            throw new IOException("cannot activate " + file);
    }

    private String resolvePrimaryStoragePath(Uri treeUri) {
        if (!DocumentsContract.isTreeUri(treeUri))
            return null;
        String documentId = DocumentsContract.getTreeDocumentId(treeUri);
        if (documentId == null || !documentId.startsWith("primary:"))
            return null;
        String relative = Uri.decode(documentId.substring("primary:".length()));
        return "/storage/emulated/0" + (relative.isEmpty() ? "" : "/" + relative);
    }

    private void refreshAccessStatus() {
        if (storageAccess != null)
            storageAccess.setVisibility(hasStorageAccess() ? View.GONE : View.VISIBLE);
    }

    private void refreshGameInspection() {
        refreshGameLanguages();
        if (gameInspection == null || gamePath == null)
            return;
        gameInspection.setVisibility(View.VISIBLE);
        String selectedPath = gamePath.getText().toString().trim();
        if (selectedPath.isEmpty()) {
            gameInspection.setText(getString(R.string.profile) + profileName(activeGameVariant)
                    + getString(R.string.profile_no_path));
            gameInspection.setTextColor(statusColor(0xff965f19, 0xffffca88));
            return;
        }
        File root = new File(selectedPath);
        if (!root.isDirectory()) {
            gameInspection.setText(getString(R.string.profile) + profileName(activeGameVariant)
                    + getString(R.string.profile_path_unavailable));
            gameInspection.setTextColor(statusColor(0xffbe4623, 0xffffaa92));
            return;
        }

        File appData = new File(root, "_appdata_");
        if (!(appData.isDirectory() ? appData.canWrite() : root.canWrite())) {
            gameInspection.setText(getString(R.string.unwritable_saves));
            gameInspection.setTextColor(statusColor(0xffbe4623, 0xffffaa92));
        } else {
            gameInspection.setVisibility(View.GONE);
        }
    }

    private boolean isEngineProcessRunning() {
        return findEngineProcessPid() > 0;
    }

    private int findEngineProcessPid() {
        ActivityManager manager = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
        if (manager == null)
            return -1;
        String engineProcess = getPackageName() + ":engine";
        List<ActivityManager.RunningAppProcessInfo> processes = manager.getRunningAppProcesses();
        if (processes == null)
            return -1;
        for (ActivityManager.RunningAppProcessInfo process : processes) {
            if (engineProcess.equals(process.processName))
                return process.pid;
        }
        return -1;
    }

    private void refreshRunningState() {
        boolean running = isEngineProcessRunning();
        if (launchButton != null)
            launchButton.setText(running ? getString(R.string.return_to_game) : getString(R.string.start_game));
        if (stopButton != null) {
            stopButton.setEnabled(running);
            stopButton.setVisibility(running ? View.VISIBLE : View.GONE);
        }
    }

    private void confirmStopEngine() {
        if (!isEngineProcessRunning()) {
            refreshRunningState();
            setStatus(getString(R.string.engine_already_stopped));
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle(getString(R.string.confirm_stop))
                .setMessage(getString(R.string.stop_warning))
                .setPositiveButton(getString(R.string.stop), (dialog, which) -> stopEngine())
                .setNegativeButton(getString(R.string.cancel), null)
                .show();
    }

    private void stopEngine() {
        setStatus(getString(R.string.stopping));
        stopEngineAttempt(0, ++stopGeneration, findEngineProcessPid());
    }

    private void stopEngineAttempt(int attempt, int generation, int requestedPid) {
        if (generation != stopGeneration)
            return;
        int enginePid = findEngineProcessPid();
        if (requestedPid > 0 && enginePid > 0 && requestedPid != enginePid)
            return; // Another session has started; never signal its PID.
        if (enginePid <= 0 && attempt > 0) {
            refreshRunningState();
            setStatus(getString(R.string.stopped));
            return;
        }

        if (enginePid > 0) {
            // Both processes belong to this application UID, so the launcher
            // can terminate a wedged engine directly. An in-process broadcast
            // is not reliable when the engine main looper itself is stalled.
            android.os.Process.killProcess(enginePid);
        } else {
            Intent stop = new Intent(this, EngineControlReceiver.class);
            stop.setAction(EngineControlReceiver.ACTION_STOP_ENGINE);
            sendBroadcast(stop);
        }
        if (attempt < 3) {
            handler.postDelayed(() -> stopEngineAttempt(attempt + 1, generation, requestedPid),
                    500L * (attempt + 1));
        } else {
            refreshRunningState();
            if (isEngineProcessRunning())
                setStatus(getString(R.string.stop_failed));
            else
                setStatus(getString(R.string.stopped));
        }
    }

    private void setStatus(String message) {
        if (status != null) {
            status.setText(message);
            status.setVisibility(message == null || message.isEmpty() ? View.GONE : View.VISIBLE);
        }
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(-1, -2);
    }

    private LinearLayout.LayoutParams weightedButton() {
        return new LinearLayout.LayoutParams(0, dp(52), 1);
    }
}
