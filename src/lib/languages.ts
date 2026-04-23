/**
 * Language dictionary — self-names only. Never localised-in-someone-else's-language.
 * See AGENTS.md §3: language select uses flags + native-script names.
 */

export type LanguageCode = string;
export const UNKNOWN_LANGUAGE = "unknown" as const;
export type LanguageCodeOrUnknown = LanguageCode | typeof UNKNOWN_LANGUAGE;

export interface Language {
  /** BCP-47 code, or "unknown". */
  code: LanguageCodeOrUnknown;
  /** The language's name written in that language's own script. */
  nativeName: string;
  /** Flag emoji. Null for "unknown". */
  flag: string | null;
  /** Writing direction. */
  dir: "ltr" | "rtl";
}

export const LANGUAGES: readonly Language[] = [
  { code: "en", nativeName: "English", flag: "🇬🇧", dir: "ltr" },
  { code: "es", nativeName: "Español", flag: "🇪🇸", dir: "ltr" },
  { code: "fr", nativeName: "Français", flag: "🇫🇷", dir: "ltr" },
  { code: "de", nativeName: "Deutsch", flag: "🇩🇪", dir: "ltr" },
  { code: "pt", nativeName: "Português", flag: "🇵🇹", dir: "ltr" },
  { code: "it", nativeName: "Italiano", flag: "🇮🇹", dir: "ltr" },
  { code: "ru", nativeName: "Русский", flag: "🇷🇺", dir: "ltr" },
  { code: "tr", nativeName: "Türkçe", flag: "🇹🇷", dir: "ltr" },
  { code: "zh", nativeName: "中文", flag: "🇨🇳", dir: "ltr" },
  { code: "ja", nativeName: "日本語", flag: "🇯🇵", dir: "ltr" },
  { code: "ko", nativeName: "한국어", flag: "🇰🇷", dir: "ltr" },
  { code: "ar", nativeName: "العربية", flag: "🇸🇦", dir: "rtl" },
  { code: "fa", nativeName: "فارسی", flag: "🇮🇷", dir: "rtl" },
  { code: "ur", nativeName: "اردو", flag: "🇵🇰", dir: "rtl" },
  { code: "he", nativeName: "עברית", flag: "🇮🇱", dir: "rtl" },
  { code: "hi", nativeName: "हिन्दी", flag: "🇮🇳", dir: "ltr" },
  { code: "bn", nativeName: "বাংলা", flag: "🇧🇩", dir: "ltr" },
  { code: "id", nativeName: "Bahasa Indonesia", flag: "🇮🇩", dir: "ltr" },
  { code: "vi", nativeName: "Tiếng Việt", flag: "🇻🇳", dir: "ltr" },
  { code: "sw", nativeName: "Kiswahili", flag: "🇰🇪", dir: "ltr" },
  { code: UNKNOWN_LANGUAGE, nativeName: "?", flag: null, dir: "ltr" },
] as const;

export function findLanguage(code: LanguageCodeOrUnknown): Language | undefined {
  return LANGUAGES.find((l) => l.code === code);
}
