"""Shared final-answer extraction from a full solution.

The candidate carries the solver's **full solution** in ``answer_text`` so the
verifier can audit the reasoning line by line (per D-06). The checkable final answer
is derived from that solution on demand -- here -- at the points that consume "the
answer": the eval scorer, the packaged ``SolutionPackage.final_answer``, and a
certifying verifier's recompute. Keeping one extractor means those consumers agree.

``extract_boxed_answer`` returns the last balanced ``\\boxed{...}`` content, normalized
(one layer of common LaTeX wrappers / ``$...$`` stripped), or ``None`` when there is no
closed box. A ``None`` means "no boxed final answer to score", not an error.
"""

from __future__ import annotations

__all__ = ["extract_boxed_answer"]

_BOXED_MARKER = "\\boxed{"
_LATEX_WRAPPERS = ("\\text", "\\mathrm", "\\mathbf", "\\mathit")


def _normalize_latex(value: str) -> str:
    """Unwrap one layer of common LaTeX answer wrappers and math delimiters."""

    v = value.strip()
    for wrapper in _LATEX_WRAPPERS:
        if v.startswith(wrapper + "{") and v.endswith("}"):
            v = v[len(wrapper) + 1 : -1].strip()
            break
    if len(v) >= 2 and v[0] == "$" and v[-1] == "$":
        v = v[1:-1].strip()
    return v


def extract_boxed_answer(text: str | None) -> str | None:
    """Return the last balanced ``\\boxed{...}`` content, normalized, or None.

    A balanced-brace scan (not a flat regex) so nested LaTeX like
    ``\\boxed{\\text{204}}`` or ``\\boxed{\\frac{408}{2}}`` is captured whole. An
    unclosed box returns None rather than a truncated fragment.
    """

    if not text:
        return None
    start = text.rfind(_BOXED_MARKER)
    if start == -1:
        return None
    i = start + len(_BOXED_MARKER)
    depth = 1
    chars: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return _normalize_latex("".join(chars)).strip()
        chars.append(ch)
        i += 1
    return None  # unclosed \boxed{
