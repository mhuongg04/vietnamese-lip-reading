from typing import Dict, List
from .text_utils import normalize_vi_eval


def levenshtein(a: List[str], b: List[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = temp
    return dp[-1]


def calc_cer_wer(ref_lines: List[str], hyp_lines: List[str], keep_tones: bool = True) -> Dict[str, float]:
    assert len(ref_lines) == len(hyp_lines), "Số dòng REF và HYP không khớp!"
    char_err = char_tot = word_err = word_tot = 0
    for r, h in zip(ref_lines, hyp_lines):
        r_n = normalize_vi_eval(r, keep_tones=keep_tones)
        h_n = normalize_vi_eval(h, keep_tones=keep_tones)

        r_chars = list(r_n.replace(" ", ""))
        h_chars = list(h_n.replace(" ", ""))
        char_err += levenshtein(r_chars, h_chars)
        char_tot += max(1, len(r_chars))

        r_words = r_n.split()
        h_words = h_n.split()
        word_err += levenshtein(r_words, h_words)
        word_tot += max(1, len(r_words))

    return {
        "CER": char_err / char_tot,
        "WER": word_err / word_tot,
    }
