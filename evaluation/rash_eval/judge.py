"""The LLM judge for the 14 descriptors.

TODO: the final judge (model, prompt and settings) will be added here by the organizers.
Until then only the stand-in below exists. It lets you run the whole pipeline without a GPU,
but its scores mean nothing clinically and must not be reported.

To add a judge, write a function or class with this call and register it in JUDGES:

    judge(field, reference, answer) -> integer from 1 to 10, or None if the reply was not valid

It must run on the organizers' own hardware: private annotations may not be sent to an outside service.
"""


def standin_judge(field, reference, answer):
    """NOT the real judge. Share of words in common with the reference, stretched to 1 to 10."""
    a, b = set(reference.lower().split()), set(answer.lower().split())
    return 1 + round(9 * len(a & b) / len(a | b))


JUDGES = {
    "standin": standin_judge,
    # "llm": LLMJudge(...),   <- final judge goes here
}
