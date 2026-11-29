"""Extract and run all ```python blocks from README.md."""
from __future__ import annotations

import pathlib
import re
import sys
import textwrap

import pytest

README = pathlib.Path(__file__).parent.parent / "README.md"


def _extract_python_blocks(text: str) -> list[str]:
    pattern = re.compile(r"```python\n(.*?)```", re.DOTALL)
    return pattern.findall(text)


blocks = _extract_python_blocks(README.read_text())


@pytest.mark.parametrize("block_idx,code", list(enumerate(blocks)))
def test_readme_block(block_idx: int, code: str, tmp_path):
    """Each ```python block in README.md executes without error."""
    # Dedent in case of indentation
    code = textwrap.dedent(code)
    # Execute in a fresh namespace
    ns: dict = {}
    exec(compile(code, f"README.md:block_{block_idx}", "exec"), ns)
