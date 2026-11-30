"""Caption prompts and post-processing shared by the web app and the benchmarks.

Keeping these in one place guarantees the benchmark measures exactly what the
app shows to the user (same prompt, same cleanup, same validity check).
"""

import re

CAPTION_PROMPT = (
    "Describe the main subject in one complete, concise sentence "
    "of at most 18 words. Return only that sentence."
)

CAPTION_RETRY_PROMPT = (
    "Do not answer with a number or answer label. Describe the visible "
    "objects, scene, or action in one complete, factual sentence of "
    "at most 18 words. Return only the caption."
)

FALLBACK_CAPTION = (
    "The model could not produce a reliable caption for this frame."
)


def clean_caption(raw_answer: str) -> str:
    answer = re.sub(
        r"^(?:(?:the\s+)?answer\s+is|answer|a)\s*:\s*",
        "",
        raw_answer.strip(),
        count=1,
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"\s+", " ", answer).strip(" \t\r\n\"'")
    complete_sentence = re.search(r"^(.+?[.!?])(?:\s|$)", answer)
    if complete_sentence:
        answer = complete_sentence.group(1)
    elif answer and answer[-1] not in ".!?":
        answer += "."
    return answer


def is_caption(value: str) -> bool:
    """True for a usable caption.

    Two real words are enough: "Empty room." and "A white wall." are valid
    captions (the old rule of >= 3 words of >= 2 letters rejected them).
    """
    return (
        len(re.findall(r"[A-Za-z]+", value)) >= 2
        and not re.fullmatch(r"[\W\d_]+", value)
        and not re.match(r"^(?:the\s+)?answer\b", value, re.IGNORECASE)
    )
