"""Japanese lyric helpers for Milestone 1 vocal evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, pstdev


SMALL_KANA = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
MORA_SMALL_EXCEPTIONS = set("っッんン")
LONG_MARK = "ー"
PUNCTUATION = set(" \t\r\n、。,.!?！？・「」『』（）()[]{}…")
ROMAJI_DIGRAPHS = {
    "kya": "きゃ",
    "kyu": "きゅ",
    "kyo": "きょ",
    "sha": "しゃ",
    "shu": "しゅ",
    "sho": "しょ",
    "sya": "しゃ",
    "syu": "しゅ",
    "syo": "しょ",
    "cha": "ちゃ",
    "chu": "ちゅ",
    "cho": "ちょ",
    "tya": "ちゃ",
    "tyu": "ちゅ",
    "tyo": "ちょ",
    "nya": "にゃ",
    "nyu": "にゅ",
    "nyo": "にょ",
    "hya": "ひゃ",
    "hyu": "ひゅ",
    "hyo": "ひょ",
    "mya": "みゃ",
    "myu": "みゅ",
    "myo": "みょ",
    "rya": "りゃ",
    "ryu": "りゅ",
    "ryo": "りょ",
    "gya": "ぎゃ",
    "gyu": "ぎゅ",
    "gyo": "ぎょ",
    "ja": "じゃ",
    "ju": "じゅ",
    "jo": "じょ",
    "jya": "じゃ",
    "jyu": "じゅ",
    "jyo": "じょ",
    "bya": "びゃ",
    "byu": "びゅ",
    "byo": "びょ",
    "pya": "ぴゃ",
    "pyu": "ぴゅ",
    "pyo": "ぴょ",
}
ROMAJI_SYLLABLES = {
    "a": "あ",
    "i": "い",
    "u": "う",
    "e": "え",
    "o": "お",
    "ka": "か",
    "ki": "き",
    "ku": "く",
    "ke": "け",
    "ko": "こ",
    "ga": "が",
    "gi": "ぎ",
    "gu": "ぐ",
    "ge": "げ",
    "go": "ご",
    "sa": "さ",
    "shi": "し",
    "si": "し",
    "su": "す",
    "se": "せ",
    "so": "そ",
    "za": "ざ",
    "ji": "じ",
    "zi": "じ",
    "zu": "ず",
    "ze": "ぜ",
    "zo": "ぞ",
    "ta": "た",
    "chi": "ち",
    "ti": "ち",
    "tsu": "つ",
    "tu": "つ",
    "te": "て",
    "to": "と",
    "da": "だ",
    "di": "ぢ",
    "du": "づ",
    "de": "で",
    "do": "ど",
    "na": "な",
    "ni": "に",
    "nu": "ぬ",
    "ne": "ね",
    "no": "の",
    "ha": "は",
    "hi": "ひ",
    "fu": "ふ",
    "hu": "ふ",
    "he": "へ",
    "ho": "ほ",
    "ba": "ば",
    "bi": "び",
    "bu": "ぶ",
    "be": "べ",
    "bo": "ぼ",
    "pa": "ぱ",
    "pi": "ぴ",
    "pu": "ぷ",
    "pe": "ぺ",
    "po": "ぽ",
    "ma": "ま",
    "mi": "み",
    "mu": "む",
    "me": "め",
    "mo": "も",
    "ya": "や",
    "yu": "ゆ",
    "yo": "よ",
    "ra": "ら",
    "ri": "り",
    "ru": "る",
    "re": "れ",
    "ro": "ろ",
    "wa": "わ",
    "wo": "を",
}


@dataclass(frozen=True)
class LyricLine:
    segment_label: str
    text_japanese: str
    reading_kana: str
    translation_english: str = ""


def katakana_to_hiragana(text: str) -> str:
    chars: list[str] = []
    for char in text:
        code = ord(char)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(char)
    return "".join(chars)


def romaji_to_hiragana(text: str) -> str:
    normalized = (
        text.lower()
        .replace("ō", "ou")
        .replace("ū", "uu")
        .replace("ā", "aa")
        .replace("ī", "ii")
        .replace("ē", "ee")
        .replace("-", " ")
    )
    out: list[str] = []
    idx = 0
    vowels = set("aeiou")
    consonants = set("bcdfghjklmpqrstvwxyz")
    while idx < len(normalized):
        char = normalized[idx]
        if not ("a" <= char <= "z"):
            out.append(char)
            idx += 1
            continue
        if (
            idx + 1 < len(normalized)
            and normalized[idx] == normalized[idx + 1]
            and char in consonants
            and char != "n"
        ):
            out.append("っ")
            idx += 1
            continue
        if char == "n":
            next_char = normalized[idx + 1] if idx + 1 < len(normalized) else ""
            if not next_char or next_char not in (vowels | {"y"}):
                out.append("ん")
                idx += 1
                continue
        matched = False
        for width in (3, 2, 1):
            chunk = normalized[idx : idx + width]
            kana = ROMAJI_DIGRAPHS.get(chunk) or ROMAJI_SYLLABLES.get(chunk)
            if kana:
                out.append(kana)
                idx += width
                matched = True
                break
        if matched:
            continue
        out.append(char)
        idx += 1
    return "".join(out)


def mora_tokens(reading_kana: str) -> tuple[str, ...]:
    text = katakana_to_hiragana(reading_kana)
    tokens: list[str] = []
    for char in text:
        if char in PUNCTUATION:
            continue
        if char in SMALL_KANA and char not in MORA_SMALL_EXCEPTIONS:
            if tokens:
                tokens[-1] += char
            else:
                tokens.append(char)
            continue
        if char == LONG_MARK or "\u3041" <= char <= "\u3096":
            tokens.append(char)
    return tuple(tokens)


def count_mora(reading_kana: str) -> int:
    return len(mora_tokens(reading_kana))


def _vowel_for_kana(char: str) -> str:
    hira = katakana_to_hiragana(char)
    if hira in "あかさたなはまやらわがざだばぱぁゃゎ":
        return "a"
    if hira in "いきしちにひみりぎじぢびぴぃ":
        return "i"
    if hira in "うくすつぬふむゆるぐずづぶぷぅゅ":
        return "u"
    if hira in "えけせてねへめれげぜでべぺぇ":
        return "e"
    if hira in "おこそとのほもよろをごぞどぼぽぉょ":
        return "o"
    if hira == "ん":
        return "n"
    if hira == "っ":
        return "q"
    return ""


def mora_vowels(tokens: tuple[str, ...]) -> tuple[str, ...]:
    vowels: list[str] = []
    for token in tokens:
        if token == LONG_MARK:
            vowels.append(vowels[-1] if vowels else "")
            continue
        vowel = ""
        for char in reversed(token):
            vowel = _vowel_for_kana(char)
            if vowel:
                break
        vowels.append(vowel)
    return tuple(vowel for vowel in vowels if vowel)


def ending_vowel_pattern(reading_kana: str, length: int = 2) -> tuple[str, ...]:
    vowels = mora_vowels(mora_tokens(reading_kana))
    if not vowels:
        return ()
    return vowels[-length:]


def pairwise_match_rate(values: tuple[tuple[str, ...], ...]) -> float:
    usable = [value for value in values if value]
    if len(usable) < 2:
        return 0.0
    pairs = 0
    matches = 0
    for left_idx in range(len(usable)):
        for right_idx in range(left_idx + 1, len(usable)):
            pairs += 1
            if usable[left_idx] == usable[right_idx]:
                matches += 1
    return matches / pairs if pairs else 0.0


def lyric_rhyme_score(lines: tuple[LyricLine, ...]) -> float:
    if len(lines) < 2:
        return 0.0
    one_vowel = tuple(ending_vowel_pattern(line.reading_kana, 1) for line in lines)
    two_vowel = tuple(ending_vowel_pattern(line.reading_kana, 2) for line in lines)
    score = 0.65 * pairwise_match_rate(one_vowel) + 0.35 * pairwise_match_rate(two_vowel)
    unique_text = len({line.text_japanese for line in lines if line.text_japanese.strip()})
    if unique_text <= max(1, len(lines) // 2):
        score *= 0.70
    return round(max(0.0, min(1.0, score)), 3)


def lyric_prosody_score(lines: tuple[LyricLine, ...]) -> float:
    counts = [count_mora(line.reading_kana) for line in lines]
    counts = [count for count in counts if count > 0]
    if not counts:
        return 0.0
    avg = mean(counts)
    variation = pstdev(counts) / avg if len(counts) > 1 and avg else 0.0
    regularity = max(0.0, 1.0 - variation / 0.35)

    def range_score(count: int) -> float:
        if 7 <= count <= 18:
            return 1.0
        if 4 <= count < 7:
            return 0.65 + 0.35 * (count - 4) / 3.0
        if 18 < count <= 24:
            return max(0.35, 1.0 - (count - 18) / 12.0)
        return 0.20

    singability = mean(range_score(count) for count in counts)
    return round(max(0.0, min(1.0, 0.65 * regularity + 0.35 * singability)), 3)


def count_similarity(mora_count: int, note_count: int) -> float:
    if mora_count <= 0 or note_count <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(mora_count - note_count) / max(mora_count, note_count))
