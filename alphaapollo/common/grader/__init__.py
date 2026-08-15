"""Answer extraction, equivalence, and grader dispatch shared by all consumers.

Three layers, deliberately separate:

* ``extract`` turns a full solution into a checkable candidate string.
* ``equivalence`` normalizes and compares two candidate strings.
* ``registry`` dispatches a prepared task's ``grader_id`` to its grader.

``declared`` is the consensus layer's own extractor and stays distinct from
``extract``; see its module docstring for why they are not merged.

This package owns math-domain knowledge (LaTeX, ``\\boxed``, answer markers) but
no product-line dependency, so reasoning verification, workflow voting, workflow
evaluation, and training reward can all reach it.
"""

from alphaapollo.common.grader.base import Grader, Verdict
from alphaapollo.common.grader.declared import (
    declared_answers_equivalent,
    extract_declared_answer,
)
from alphaapollo.common.grader.equivalence import answers_equivalent, normalize_final_answer
from alphaapollo.common.grader.extract import extract_boxed_answer, extract_final_answer
from alphaapollo.common.grader.math.integer import (
    check_integer_answer,
    normalize_integer_answer,
)
from alphaapollo.common.grader.registry import (
    available_graders,
    get_grader,
    grade,
    register_grader,
)

__all__ = [
    "Grader",
    "Verdict",
    "answers_equivalent",
    "available_graders",
    "check_integer_answer",
    "declared_answers_equivalent",
    "extract_boxed_answer",
    "extract_declared_answer",
    "extract_final_answer",
    "get_grader",
    "grade",
    "normalize_final_answer",
    "normalize_integer_answer",
    "register_grader",
]
