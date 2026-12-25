"""需要训练产物(.gitignore 掉的模型/语料)的老测试:产物不在就跳过,别报红。"""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_NEEDS = {
    "test_classify.py::test_model": "classify/models/classify_by_word_100_20_2.model",
    "test_seq2seq_api.py::test_dataset": "corpus/brain/test_input.txt",
    "test_seq2seq_api.py::test_dataloader": "corpus/brain/train_input.txt",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        key = f"{Path(item.fspath).name}::{item.name}"
        need = _NEEDS.get(key)
        if need and not (ROOT / need).exists():
            item.add_marker(pytest.mark.skip(reason=f"缺训练产物 {need}(未入库)"))
