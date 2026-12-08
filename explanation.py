
"""
Plain-language explanations for the COPD severity prediction.

Design rule:
1. ML model predicts.
2. Decision Tree extracts decision facts.
3. Gemini explains those facts in simple language.
4. If Gemini fails, template explanation is used.
"""

import os
import re
import json
import time

# ---------------------------------------------------------
# ENVIRONMENT CONFIGURATION
# ---------------------------------------------------------

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROMPT_VERSION = "v2"

# Keep model configurable through .env
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
)

# ---------------------------------------------------------
# FEATURE INFORMATION
# ---------------------------------------------------------

FEATURE_INFO = {
    "AGE": ("Age", " years"),
    "PackHistory": ("Smoking history", " pack-years"),
    "MWT1": ("Walk test (attempt 1)", ""),
    "MWT2": ("Walk test (attempt 2)", ""),
    "MWT1Best": ("Walk test (best)", ""),
    "FEV1": ("FEV1", " L"),
    "FEV1PRED": ("FEV1 % predicted", "%"),
    "FVC": ("FVC", " L"),
    "FVCPRED": ("FVC % predicted", "%"),
    "CAT": ("CAT score", ""),
    "SGRQ": ("SGRQ score", ""),
    "AGEquartiles": ("Age group (quartile)", ""),
    "gender": ("Gender (coded value)", ""),
    "smoking": ("Smoking status (coded value)", ""),
    "Diabetes": ("Diabetes (coded 0/1)", ""),
    "muscular": ("Muscular condition (coded 0/1)", ""),
    "hypertension": ("Hypertension (coded 0/1)", ""),
    "AtrialFib": ("Atrial fibrillation (coded 0/1)", ""),
}

# ---------------------------------------------------------
# VALIDATION RANGES
# ---------------------------------------------------------

VALID_RANGES = {
    "AGE": (18.0, 110.0),
    "PackHistory": (0.0, 200.0),
    "MWT1": (0.0, 1000.0),
    "MWT2": (0.0, 1000.0),
    "MWT1Best": (0.0, 1000.0),
    "FEV1": (0.0, 8.0),
    "FEV1PRED": (0.0, 150.0),
    "FVC": (0.0, 10.0),
    "FVCPRED": (0.0, 200.0),
    "CAT": (0.0, 40.0),
    "SGRQ": (0.0, 100.0),
    "AGEquartiles": (1.0, 4.0),
    "gender": (0.0, 1.0),
    "smoking": (1.0, 2.0),
    "Diabetes": (0.0, 1.0),
    "muscular": (0.0, 1.0),
    "hypertension": (0.0, 1.0),
    "AtrialFib": (0.0, 1.0),
}

DISCLAIMER = (
    "This is an educational prototype, not a medical diagnosis. "
    "Please discuss your results with a qualified healthcare professional."
)

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def _label(feature):
    return FEATURE_INFO.get(feature, (feature, ""))[0]


def _unit(feature):
    return FEATURE_INFO.get(feature, (feature, ""))[1]


def _fmt(feature, number):
    return f"{number:g}{_unit(feature)}"


# ---------------------------------------------------------
# DECISION TREE FACT EXTRACTION
# ---------------------------------------------------------

def _tighten(steps):
    """
    Merge repeated checks on one feature into its tightest bounds.
    """

    order = []
    best = {}

    for step in steps:

        key = (step["feature"], step["op"])

        if step["feature"] not in order:
            order.append(step["feature"])

        if key not in best:
            best[key] = step

        elif (
            step["op"] == "<="
            and step["threshold"] < best[key]["threshold"]
        ):
            best[key] = step

        elif (
            step["op"] == ">"
            and step["threshold"] > best[key]["threshold"]
        ):
            best[key] = step

    return [
        best[(feature, op)]
        for feature in order
        for op in ("<=", ">")
        if (feature, op) in best
    ]


def get_decision_facts(
    model,
    input_row,
    feature_names,
    defaulted_fields
):
    """
    Extract decision facts from the trained model.

    input_row:
        One-row DataFrame in training column order.

    defaulted_fields:
        Features where training-data median was used.
    """

    defaulted = set(defaulted_fields)

    predicted = str(model.predict(input_row)[0])

    steps = []

    tree = getattr(model, "tree_", None)

    if tree is not None:

        for node in model.decision_path(input_row).indices:

            if tree.children_left[node] == tree.children_right[node]:
                continue

            feature = feature_names[tree.feature[node]]

            threshold = float(tree.threshold[node])

            value = float(input_row.iloc[0][feature])

            steps.append({
                "feature": feature,
                "value": value,
                "op": "<=" if value <= threshold else ">",
                "threshold": round(threshold, 2),
                "defaulted": feature in defaulted
            })

    return {
        "predicted_class": predicted,
        "decision_path": _tighten(steps),
        "defaulted_fields": sorted(defaulted)
    }


# ---------------------------------------------------------
# GROUP DECISION PATH
# ---------------------------------------------------------

def _group_by_feature(steps):

    grouped = {}

    for step in steps:

        group = grouped.setdefault(
            step["feature"],
            {
                "feature": step["feature"],
                "value": step["value"],
                "above": None,
                "at_or_below": None,
                "defaulted": step["defaulted"]
            }
        )

        if step["op"] == "<=":
            group["at_or_below"] = step["threshold"]

        else:
            group["above"] = step["threshold"]

    return list(grouped.values())


def _describe_group(group):

    feature = group["feature"]

    if (
        group["above"] is not None
        and group["at_or_below"] is not None
    ):

        relation = (
            f"above {_fmt(feature, group['above'])} "
            f"and at or below "
            f"{_fmt(feature, group['at_or_below'])}"
        )

    elif group["at_or_below"] is not None:

        relation = (
            f"at or below {_fmt(feature, group['at_or_below'])}"
        )

    else:

        relation = f"above {_fmt(feature, group['above'])}"

    return (
        f"{_label(feature)} was "
        f"{_fmt(feature, group['value'])}, {relation}"
    )


# ---------------------------------------------------------
# TEMPLATE EXPLANATION
# ---------------------------------------------------------

def template_explanation(facts):
    """
    Rule-based explanation.
    Works without Gemini or internet.
    """

    parts = [
        (
            f"The model placed this record in the "
            f"{facts['predicted_class']} COPD severity group."
        )
    ]

    groups = _group_by_feature(facts["decision_path"])

    if groups:

        parts.append(
            "To get there it checked: "
            + "; ".join(
                _describe_group(group)
                for group in groups
            )
            + "."
        )

    parts.extend(
        (
            f"{_label(group['feature'])} was not entered, "
            "so the training-data median was used for it."
        )
        for group in groups
        if group["defaulted"]
    )

    parts.append(DISCLAIMER)

    return " ".join(parts)


# ---------------------------------------------------------
# GEMINI SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You explain the output of a machine-learning model
that predicts COPD severity class.

You will receive FACTS as JSON.

Rewrite them as a short, friendly explanation
for a non-expert.

Rules:

1. Use ONLY the facts provided.
2. Do not introduce any number not in the facts.
3. Do not diagnose the user.
4. Do not provide treatment or medication advice.
5. Do not give lifestyle advice.
6. Do not say how serious the condition is for the person.
7. If a feature has defaulted=true, explain that it was
   not entered and the training-data median was used.
8. Do not invent medical facts.
9. Use simple language.
10. Keep the answer under 120 words.
11. End by saying this is an educational prototype
    and the user should talk to a qualified healthcare professional.
"""


# ---------------------------------------------------------
# BUILD GEMINI PROMPT
# ---------------------------------------------------------

def build_prompt(facts):

    checks = [
        {
            "feature": _label(group["feature"]),
            "value": group["value"],
            "above": group["above"],
            "at_or_below": group["at_or_below"],
            "defaulted": group["defaulted"]
        }
        for group in _group_by_feature(facts["decision_path"])
    ]

    return (
        "FACTS:\n"
        + json.dumps(
            {
                "predicted_class": facts["predicted_class"],
                "checks": checks
            },
            indent=2
        )
    )


# ---------------------------------------------------------
# GEMINI API WITH AUTOMATIC RETRY
# ---------------------------------------------------------


def _call_gemini(system_prompt, user_prompt):
    """Call Gemini with timeout and one retry for temporary errors."""

    import time
    from google import genai
    from google.genai import types

    # Request timeout: 30 seconds.
    client = genai.Client(
        http_options=types.HttpOptions(timeout=30000)
    )

    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt
                )
            )

            return (response.text or "").strip()

        except Exception as exc:

            error = str(exc).upper()

            temporary_error = any(
                message in error
                for message in [
                    "503",
                    "UNAVAILABLE",
                    "504",
                    "DEADLINE_EXCEEDED",
                    "TIMEOUT",
                    "TIMED OUT",
                    "CONNECTION RESET",
                    "10054",
                    "CONNECTION ERROR"
                ]
            )

            # Do not retry permanent errors or retry after second attempt.
            if not temporary_error or attempt == 1:
                raise

            print(
                "Gemini temporarily unavailable. "
                "Retrying once in 2 seconds..."
            )

            time.sleep(2)


# ---------------------------------------------------------
# NUMBER VALIDATION
# ---------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text):

    return {
        round(float(number), 2)
        for number in _NUMBER.findall(text)
    }


def _invented_numbers(llm_text, facts):
    """
    Detect numbers in Gemini output
    that were not included in the facts.
    """

    allowed = _numbers(build_prompt(facts))

    return sorted(
        _numbers(llm_text) - allowed
    )


# ---------------------------------------------------------
# MAIN EXPLANATION FUNCTION
# ---------------------------------------------------------

def generate_explanation(facts):
    """
    Returns:

    {
        "text": explanation,
        "source": gemini or template,
        "error": error information
    }
    """

    fallback = template_explanation(facts)

    # Check API key
    if not (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    ):

        return {
            "text": fallback,
            "source": "template",
            "error": "No Gemini API key found in environment."
        }

    # Call Gemini
    try:

        text = _call_gemini(
            SYSTEM_PROMPT,
            build_prompt(facts)
        )

    except Exception as exc:

        return {
            "text": fallback,
            "source": "template",
            "error": (
                f"Gemini call failed "
                f"({type(exc).__name__}: {exc})."
            )
        }

    # Check empty response
    if not text:

        return {
            "text": fallback,
            "source": "template",
            "error": "Gemini returned an empty answer."
        }

    # Check hallucinated numbers
    invented = _invented_numbers(text, facts)

    if invented:

        return {
            "text": fallback,
            "source": "template",
            "error": (
                "Gemini used numbers not present in facts: "
                f"{invented}"
            )
        }

    # Successful Gemini response
    return {
        "text": text,
        "source": f"gemini:{GEMINI_MODEL}",
        "error": None
    }
