package org.openxray.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;

import java.util.function.IntConsumer;

public final class TouchLayoutActivity extends Activity {
    private TouchControlsView controls;
    private Button selected;
    private String[] names;

    @Override
    protected void attachBaseContext(Context base) {
        super.attachBaseContext(LauncherActivity.localizedContext(base));
    }

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN |
            View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xff30393b);
        controls = new TouchControlsView(this);
        root.addView(controls);
        names = getResources().getStringArray(R.array.control_names);
        LinearLayout bar = new LinearLayout(this);
        FrameLayout.LayoutParams params = new FrameLayout.LayoutParams(-2, -2, Gravity.CENTER);
        root.addView(bar, params);
        selected = button(bar, R.string.touch_edit, v -> adjust(controls.selected - TouchControlsView.STICK));
        button(bar, R.string.touch_list, v -> choose());
        controls.onSelection = () -> selected.setText(names[controls.selected - TouchControlsView.STICK] + " ⚙");
        controls.onSelection.run();
        button(bar, R.string.touch_reset, v -> { controls.resetLayout(); controls.onSelection.run(); });
        button(bar, android.R.string.cancel, v -> finish());
        button(bar, R.string.touch_save, v -> {
            controls.saveLayout();
            finish();
        });
        button(bar, R.string.touch_move_bar, v -> {
            params.gravity = params.gravity == Gravity.CENTER ? Gravity.TOP | Gravity.CENTER_HORIZONTAL : Gravity.CENTER;
            bar.setLayoutParams(params);
        });
        setContentView(root);
    }

    private Button button(LinearLayout bar, int label, View.OnClickListener action) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setOnClickListener(action);
        bar.addView(button);
        return button;
    }

    private void choose() {
        new AlertDialog.Builder(this).setTitle(R.string.touch_edit)
            .setSingleChoiceItems(names, controls.selected - TouchControlsView.STICK, (dialog, index) -> {
                dialog.dismiss();
                controls.select(index + TouchControlsView.STICK);
                adjust(index);
            }).show();
    }

    private void adjust(int index) {
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        slider(panel, R.string.touch_size, 2, 3, 24);
        if (controls.selected < TouchControlsView.COLLAPSE) {
            slider(panel, R.string.touch_opacity, 3, 0, 100);
            CheckBox pinned = new CheckBox(this);
            pinned.setText(R.string.touch_pin);
            pinned.setChecked(controls.pinned());
            pinned.setOnCheckedChangeListener((button, checked) -> controls.pin(checked));
            panel.addView(pinned);
            if (controls.selected == TouchControlsView.CONTROL_SPRINT) {
                CheckBox autoRun = new CheckBox(this);
                autoRun.setText(R.string.touch_allow_auto_run);
                autoRun.setChecked(controls.allowAutoRun);
                autoRun.setOnCheckedChangeListener((button, checked) -> controls.allowAutoRun = checked);
                panel.addView(autoRun);
            }
        }
        new AlertDialog.Builder(this).setTitle(names[index]).setView(panel)
            .setPositiveButton(android.R.string.ok, null).show();
    }

    static void showSensitivity(Context context) {
        SharedPreferences prefs = context.getSharedPreferences(TouchInput.PREFERENCES, Context.MODE_PRIVATE);
        SharedPreferences.Editor changes = prefs.edit();
        LinearLayout panel = new LinearLayout(context);
        panel.setOrientation(LinearLayout.VERTICAL);
        slider(panel, R.string.touch_camera_speed, 25, 300,
                prefs.getInt(TouchInput.LOOK, TouchInput.DEFAULT_SENSITIVITY),
                value -> changes.putInt(TouchInput.LOOK, value));
        slider(panel, R.string.touch_aim_speed, 25, 300,
                prefs.getInt(TouchInput.AIM, TouchInput.DEFAULT_SENSITIVITY),
                value -> changes.putInt(TouchInput.AIM, value));
        new AlertDialog.Builder(context).setTitle(R.string.touch_sensitivity).setView(panel)
            .setPositiveButton(R.string.touch_save, (dialog, which) -> changes.apply())
            .setNeutralButton(R.string.touch_reset, (dialog, which) ->
                prefs.edit().remove(TouchInput.LOOK).remove(TouchInput.AIM).apply())
            .setNegativeButton(android.R.string.cancel, null).show();
    }

    private void slider(LinearLayout panel, int label, int property, int min, int max) {
        slider(panel, label, min, max, Math.round(controls.property(property)),
                value -> controls.setProperty(property, value));
    }

    private static void slider(LinearLayout panel, int label, int min, int max, int initial, IntConsumer changed) {
        Context context = panel.getContext();
        TextView title = new TextView(context);
        panel.addView(title);
        SeekBar slider = new SeekBar(context);
        slider.setMax(max - min);
        slider.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onStartTrackingTouch(SeekBar bar) {}
            public void onStopTrackingTouch(SeekBar bar) {}
            public void onProgressChanged(SeekBar bar, int value, boolean user) {
                changed.accept(min + value);
                title.setText(context.getString(label, min + value));
            }
        });
        title.setText(context.getString(label, initial));
        slider.setProgress(initial - min);
        panel.addView(slider);
    }
}
