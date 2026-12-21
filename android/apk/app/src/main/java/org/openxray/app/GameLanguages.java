package org.openxray.app;

import java.io.File;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

final class GameLanguages {
    private static final Map<String, String> TAGS = pairs(
            "rus", "ru", "eng", "en", "ger", "de",
            "fra", "fr", "ita", "it", "spa", "es",
            "pol", "pl", "cze", "cs", "ukr", "uk",
            "jpn", "ja", "kor", "ko", "chs", "zh-Hans",
            "cht", "zh-Hant", "hun", "hu", "tur", "tr");
    private static final Map<String, String> ARCHIVE_NAMES = pairs(
            "russian", "rus", "english", "eng", "german", "ger",
            "french", "fra", "italian", "ita", "spanish", "spa",
            "polish", "pol", "czech", "cze", "ukrainian", "ukr",
            "japanese", "jpn", "korean", "kor", "hungarian", "hun",
            "turkish", "tur");
    private static final Pattern ARCHIVE = Pattern.compile("(?:x|localization[_-])?([a-z]+)(?:[_-]text)?\\.(?:xdb|db)[a-z0-9]*");

    private GameLanguages() {}

    private static Map<String, String> pairs(String... values) {
        Map<String, String> result = new HashMap<>();
        for (int i = 0; i < values.length; i += 2)
            result.put(values[i], values[i + 1]);
        return result;
    }

    static boolean validCode(String code) {
        return code.matches("[a-z][a-z0-9_-]{1,23}");
    }

    static String[] find(File root) {
        TreeSet<String> languages = new TreeSet<>();
        for (String config : new String[]{"gamedata/configs/text", "gamedata/config/text"}) {
            File[] directories = new File(root, config).listFiles(File::isDirectory);
            if (directories == null)
                continue;
            for (File folder : directories) {
                String code = folder.getName();
                if (validCode(code) && !code.equals("map_desc")) {
                    File[] texts = folder.listFiles(file -> file.isFile()
                            && file.getName().endsWith(".xml") && !file.getName().equals("openxray.xml"));
                    if (texts != null && texts.length > 0)
                        languages.add(code);
                }
            }
        }
        for (File directory : new File[]{root, new File(root, "localization")}) {
            File[] files = directory.listFiles(File::isFile);
            if (files == null)
                continue;
            for (File file : files) {
                Matcher match = ARCHIVE.matcher(file.getName().toLowerCase(Locale.ROOT));
                if (match.matches()) {
                    String name = match.group(1);
                    String code = ARCHIVE_NAMES.getOrDefault(name, name);
                    if (TAGS.containsKey(code) && file.length() > 0)
                        languages.add(code);
                }
            }
        }
        return languages.toArray(new String[0]);
    }

    static String label(String code, Locale locale) {
        String tag = TAGS.get(code);
        if (tag == null)
            return code;
        String name = Locale.forLanguageTag(tag).getDisplayLanguage(locale);
        return Character.toUpperCase(name.charAt(0)) + name.substring(1);
    }
}
