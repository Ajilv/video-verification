"""Turn a transcript of spoken numbers into a digit string, and compare it.

Speech recognition writes the same utterance many ways: "4 7 2 9", "4729",
"four seven two nine", "forty-seven twenty-nine", "٤٧٢٩", "चार सात दो नौ". The
challenge only cares about the sequence of digits, so everything is reduced to
that before comparing.
"""

import unicodedata

# Single-digit words per language. Keys are compared after lower-casing and
# stripping accents, so "três" and "tres" both match.
_DIGIT_WORDS: dict[str, dict[str, str]] = {
    "en": {
        "zero": "0",
        "oh": "0",
        "o": "0",
        "nought": "0",
        "one": "1",
        "two": "2",
        "to": "2",
        "too": "2",
        "three": "3",
        "four": "4",
        "for": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "ate": "8",
        "nine": "9",
    },
    "es": {
        "cero": "0",
        "uno": "1",
        "una": "1",
        "un": "1",
        "dos": "2",
        "tres": "3",
        "cuatro": "4",
        "cinco": "5",
        "seis": "6",
        "siete": "7",
        "ocho": "8",
        "nueve": "9",
    },
    "fr": {
        "zero": "0",
        "un": "1",
        "une": "1",
        "deux": "2",
        "trois": "3",
        "quatre": "4",
        "cinq": "5",
        "six": "6",
        "sept": "7",
        "huit": "8",
        "neuf": "9",
    },
    "de": {
        "null": "0",
        "eins": "1",
        "ein": "1",
        "zwei": "2",
        "zwo": "2",
        "drei": "3",
        "vier": "4",
        "funf": "5",
        "fuenf": "5",
        "sechs": "6",
        "sieben": "7",
        "acht": "8",
        "neun": "9",
    },
    "it": {
        "zero": "0",
        "uno": "1",
        "una": "1",
        "due": "2",
        "tre": "3",
        "quattro": "4",
        "cinque": "5",
        "sei": "6",
        "sette": "7",
        "otto": "8",
        "nove": "9",
    },
    "pt": {
        "zero": "0",
        "um": "1",
        "uma": "1",
        "dois": "2",
        "duas": "2",
        "tres": "3",
        "quatro": "4",
        "cinco": "5",
        "seis": "6",
        "meia": "6",
        "sete": "7",
        "oito": "8",
        "nove": "9",
    },
    "ru": {
        "ноль": "0",
        "нуль": "0",
        "один": "1",
        "одна": "1",
        "два": "2",
        "две": "2",
        "три": "3",
        "четыре": "4",
        "пять": "5",
        "шесть": "6",
        "семь": "7",
        "восемь": "8",
        "девять": "9",
    },
    "ar": {
        "صفر": "0",
        "واحد": "1",
        "واحدة": "1",
        "اثنان": "2",
        "اثنين": "2",
        "إثنان": "2",
        "إثنين": "2",
        "اتنين": "2",
        "ثلاثة": "3",
        "ثلاث": "3",
        "تلاتة": "3",
        "أربعة": "4",
        "اربعة": "4",
        "أربع": "4",
        "اربع": "4",
        "خمسة": "5",
        "خمس": "5",
        "ستة": "6",
        "ست": "6",
        "سبعة": "7",
        "سبع": "7",
        "ثمانية": "8",
        "ثماني": "8",
        "ثمان": "8",
        "تمانية": "8",
        "تسعة": "9",
        "تسع": "9",
    },
    "hi": {
        "शून्य": "0",
        "एक": "1",
        "दो": "2",
        "तीन": "3",
        "चार": "4",
        "पांच": "5",
        "पाँच": "5",
        "छह": "6",
        "छः": "6",
        "छे": "6",
        "सात": "7",
        "आठ": "8",
        "नौ": "9",
        # Romanised Hindi, which Whisper sometimes produces.
        "shunya": "0",
        "ek": "1",
        "do": "2",
        "teen": "3",
        "char": "4",
        "chaar": "4",
        "paanch": "5",
        "panch": "5",
        "chhah": "6",
        "chhe": "6",
        "saat": "7",
        "aath": "8",
        "nau": "9",
    },
    # Urdu, and Hindi speech that Whisper writes in Urdu script.
    "ur": {
        "صفر": "0",
        "ایک": "1",
        "دو": "2",
        "تین": "3",
        "چار": "4",
        "پانچ": "5",
        "چھ": "6",
        "چھے": "6",
        "چھہ": "6",
        "سات": "7",
        "آٹھ": "8",
        "نو": "9",
        "نَو": "9",
    },
}

# Chinese/Japanese numerals: each character is one digit.
_CJK_DIGITS = {
    "〇": "0",
    "零": "0",
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}

# English number words above nine, for "forty-seven" style readings.
_EN_TEENS = {
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
}
_EN_TENS = {
    "twenty": "2",
    "thirty": "3",
    "forty": "4",
    "fourty": "4",
    "fifty": "5",
    "sixty": "6",
    "seventy": "7",
    "eighty": "8",
    "ninety": "9",
}
_EN_REPEATS = {"double": 2, "triple": 3}

# Words that are only filler between digits ("and", "um", Arabic "و").
_FILLER = {
    "and",
    "um",
    "uh",
    "er",
    "the",
    "numbers",
    "number",
    "is",
    "are",
    "و",
    "y",
    "et",
    "und",
    "e",
}

# English homophones of digits. Only trusted when the session is English, or
# they would turn ordinary words into digits.
_EN_HOMOPHONES = {"to", "too", "for", "o", "ate"}


def _tokens(text: str) -> list[str]:
    r"""Split text into words, keeping combining marks attached.

    ``re``'s ``\w`` treats Devanagari vowel signs as non-word characters and
    would cut "चार" into pieces, so words are built from Unicode categories:
    letters, numbers and marks belong to a word, anything else separates words.
    """
    words: list[str] = []
    current: list[str] = []
    for ch in text:
        if unicodedata.category(ch)[0] in "LNM":
            current.append(ch)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _strip_accents(text: str) -> str:
    """Remove Latin combining accents, leaving other scripts untouched."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = []
    for ch in decomposed:
        if unicodedata.category(ch) == "Mn" and unicodedata.name(ch, "").startswith("COMBINING"):
            continue
        kept.append(ch)
    return unicodedata.normalize("NFC", "".join(kept))


# Arabic letters with several common spellings, folded to one. Speech
# recognition writes "أربعة" as "اربعه" as often as not, and short vowel marks
# and the stretching tatweel are optional.
# Folds Arabic spelling variants, and the Urdu letters that stand for the same
# sounds (ی ک ہ ھ ۃ), so one lookup serves both scripts.
_AR_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ـ": None,
        "ی": "ي",
        "ک": "ك",
        "ہ": "ه",
        "ھ": "ه",
        "ۃ": "ه",
    }
)
_AR_MARKS = {chr(c) for c in range(0x064B, 0x0653)} | {"\u0670"}


def _fold_arabic(word: str) -> str:
    return "".join(ch for ch in word if ch not in _AR_MARKS).translate(_AR_FOLD)


_AR_WORDS = {_fold_arabic(k): v for k, v in _DIGIT_WORDS["ar"].items()}
_UR_WORDS = {_fold_arabic(k): v for k, v in _DIGIT_WORDS["ur"].items()}


def _is_arabic(word: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in word)


def _lookup_arabic(word: str, language: str | None = None) -> str | None:
    """Look up an Arabic-script word in the Arabic and Urdu tables.

    Hindi and Urdu sessions try Urdu first; every other session tries Arabic
    first. The two tables share no spelling with a different value.
    """
    folded = _fold_arabic(word)
    tables = (_UR_WORDS, _AR_WORDS) if language in ("hi", "ur") else (_AR_WORDS, _UR_WORDS)
    for table in tables:
        if folded in table:
            return table[folded]
        # "and" (و) is written joined to the next word: "وسبعة" is "and seven".
        if folded.startswith("و") and folded[1:] in table:
            return table[folded[1:]]
    return None


def _lookup_word(word: str, language: str | None) -> str | None:
    """Find a single-digit word, preferring the session's own language."""
    if language and language in _DIGIT_WORDS and word in _DIGIT_WORDS[language]:
        return _DIGIT_WORDS[language][word]
    if _is_arabic(word):
        return _lookup_arabic(word, language)
    # A user may answer in English whatever the session language.
    english = _DIGIT_WORDS["en"].get(word)
    if english is not None and (language in (None, "en") or word not in _EN_HOMOPHONES):
        return english
    # Speech recognition sometimes answers in another script (Arabic digits
    # words in an English session, Devanagari in a romanised one). Only
    # non-Latin words fall back across languages: Latin-script words such as
    # "do", "tre" or "sei" are ordinary words in other languages.
    if not word.isascii():
        for table in _DIGIT_WORDS.values():
            if word in table:
                return table[word]
    return None


def extract_digits(transcript: str, language: str | None = None) -> str:
    """Reduce a transcript to the sequence of digits it contains.

    Args:
        transcript: Text from speech recognition.
        language: ISO 639-1 code of the session, used to prefer that language's
            number words.

    Returns:
        The digits in spoken order, for example ``"4729"``. Empty when none
        were found.
    """
    text = _strip_accents(transcript.lower()).replace("-", " ")
    tokens = _tokens(text)
    out: list[str] = []
    repeat = 1
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1

        # Unicode digits in any script (ASCII, Arabic-Indic, Devanagari ...).
        # "double" before a numeral doubles its first digit: Whisper writes
        # "double nine four eight" as "Double 948".
        if all(unicodedata.digit(ch, -1) >= 0 for ch in token):
            found = [str(unicodedata.digit(ch)) for ch in token]
            out.extend([found[0]] * (repeat - 1) + found)
            repeat = 1
            continue
        if all(ch in _CJK_DIGITS for ch in token):
            found = [_CJK_DIGITS[ch] for ch in token]
            out.extend([found[0]] * (repeat - 1) + found)
            repeat = 1
            continue

        if token in _EN_REPEATS:
            repeat = _EN_REPEATS[token]
            continue
        if token in _EN_TEENS:
            out.append(_EN_TEENS[token])
            repeat = 1
            continue
        if token in _EN_TENS:
            unit = "0"
            if i < len(tokens):
                follow = _lookup_word(tokens[i], "en")
                if (
                    follow is not None
                    and follow != "0"
                    and tokens[i] not in {"o", "oh", "to", "too", "for", "ate"}
                ):
                    unit = follow
                    i += 1
            out.append(_EN_TENS[token] + unit)
            repeat = 1
            continue

        digit = _lookup_word(token, language)
        if digit is not None:
            out.append(digit * repeat)
            repeat = 1
            continue
        if token in _FILLER:
            continue
        # Any other word is ignored; the comparison tolerates the noise.
        repeat = 1
    return "".join(out)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        The minimum number of single-character insertions, deletions or
        substitutions that turn ``a`` into ``b``.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def digits_match(expected: str, heard: str, max_edits: int) -> tuple[bool, int]:
    """Decide whether the heard digits are close enough to the expected ones.

    A single slip is allowed on four or more digits because speech recognition
    makes them ("sixteen" heard as "sixty"); a shorter code must be exact.

    Two kinds of extra digits are not slips and are dropped first:

    - Zeros, when the code has none. Challenges never contain 0, and "oh",
      "O" and "zero" turn up in transcripts as hesitations ("Oh, 4 7 2 9").
    - Words around the code. "I'm going to read the numbers for you: 4729"
      reads as 244729 ("to", "for"), and a user may say the code twice. The
      code counts as heard when it appears exactly, in one piece, in at most
      twice its length of digits, so reciting every digit still fails.

    Args:
        expected: The digits the session asked for.
        heard: The digits extracted from the transcript.
        max_edits: Largest edit distance accepted for codes of four or more digits.

    Returns:
        ``(matched, distance)``.
    """
    if "0" not in expected:
        heard = heard.replace("0", "")
    distance = edit_distance(expected, heard)
    allowed = max_edits if len(expected) >= 4 else 0
    if heard and expected in heard and len(heard) <= 2 * len(expected):
        return True, distance
    return (bool(heard) and distance <= allowed), distance
