package org.openxray.app;

enum VulkanQualityOption {
    SUN_SHADOWS("sun-shadows", "Солнечные тени", new int[]{0, 1}, "Выкл.", "Вкл."),
    LOCAL_LIGHTS("local-lights", "Локальные источники света", new int[]{0}, "Выкл."),
    LOCAL_SHADOWS("local-shadows", "Тени от фонарей и ламп", new int[]{0, 1, 2},
            "Выкл.", "До 1 источника каждого типа", "До 2 источников каждого типа"),
    GRASS("grass", "Дальность травы", new int[]{0, 20, 40, 60, 80},
            "Выкл.", "20 м", "40 м", "60 м", "80 м"),
    PARTICLES("particles", "Частицы эффектов", new int[]{0, 25, 50, 100},
            "Выкл.", "25%", "50%", "100%"),
    OCCLUSION("occlusion", "Затенение в углах (SSAO)", new int[]{0}, "Выкл."),
    ANTIALIASING("antialiasing", "Сглаживание", new int[]{0, 1}, "Выкл.", "FXAA"),
    ANISOTROPY("anisotropy", "Анизотропная фильтрация", new int[]{1, 2, 4, 8, 16},
            "Выкл.", "2×", "4×", "8×", "16×"),
    VOLUMETRIC("volumetric", "Объёмный свет", new int[]{0, 1}, "Выкл.", "Вкл."),
    DIRECT_COMPOSITE("direct-composite", "Прямой композитинг", new int[]{0, 1}, "Выкл.", "Вкл."),
    LEAN_COMPOSITE("lean-composite", "Облегчённый композитинг", new int[]{0, 1}, "Выкл.", "Вкл."),
    LEVEL_INDIRECT_BATCH("level-indirect-batch", "Группировка отрисовок (indirect)", new int[]{0, 1}, "Выкл.", "Вкл."),
    LUAJIT_USERDATA_SCAN("luajit-userdata-scan", "LuaJIT: упорядоченное сканирование userdata",
            new int[]{0, 1}, "Выкл.", "Вкл."),
    FRAME_GENERATION("frame-generation", "Генерация кадров FSR 3", new int[]{0, 1},
            "Выкл.", "Вкл. (FSR 3.1, Vulkan ARM64)");

    final String key;
    final String title;
    final int[] values;
    final String[] labels;

    VulkanQualityOption(String key, String title, int[] values, String... labels) {
        this.key = key;
        this.title = title;
        this.values = values;
        this.labels = new String[labels.length + 1];
        this.labels[0] = "Как в игре / пресете";
        System.arraycopy(labels, 0, this.labels, 1, labels.length);
    }

    String preference() { return "vulkan_quality_" + key; }
    String extra() { return "org.openxray.extra.VULKAN_QUALITY_" + name(); }
    String argument() { return "-android-vk-" + key; }

    int selection(int value) {
        for (int index = 0; index < values.length; ++index) {
            if (values[index] == value)
                return index + 1;
        }
        return 0;
    }

    int value(int selection) {
        return selection > 0 && selection <= values.length ? values[selection - 1] : -1;
    }
}
