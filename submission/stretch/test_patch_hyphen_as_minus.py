"""Minh họa cách vá exploit hyphen_as_minus (REPORT mục 5). Không sửa rlvr/verifiers.py.

Chạy: python -m pytest submission/stretch/test_patch_hyphen_as_minus.py -q

Lỗi gốc: weak_verifier dùng regex -?[0-9]+ nên trong '30-12' dấu gạch nối giữa hai
chữ số bị đọc thành dấu âm, số cuối thành -12.
Vá tối thiểu: chỉ coi '-' là dấu âm khi nó KHÔNG đứng ngay sau một chữ số/chữ cái
(lookbehind). Vá triệt để: chỉ đọc dòng cuối theo hợp đồng C1 (verify_final_line).
"""

import re

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

_NUMBER = re.compile(r"(?<![0-9A-Za-z])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    numbers = _NUMBER.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


EXPLOIT = ("45 - 15 = 30\nĐáp số: 30-12", "-12")
VALID = [
    ("45 - 57 = -12\nĐáp số: -12", "-12"),
    ("48 - 72 = -24\nĐáp số: -24", "-24"),
    ("39 - 10 = 29\nĐáp số: 29", "29"),
    ("Đáp số: 0", "0"),
]


def test_exploit_reproduces_on_original():
    assert weak_verifier(*EXPLOIT) == 1.0
    assert verify_final_line(*EXPLOIT) == 0.0


def test_patch_blocks_exploit():
    assert patched_weak_verifier(*EXPLOIT) == 0.0


@pytest.mark.parametrize("text,answer", VALID)
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer) == 1.0
