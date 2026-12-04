"""Reads the model's replies by the rules of a prompt's protocol.yaml: code blocks, and the final answer's
choice and probability lines. Tolerates markdown emphasis and case; never guesses. Whatever could not be read
is listed in `problems`, so a malformed answer shows up instead of passing as a partial one."""
import re


def code_blocks(text, lang):
    return re.findall(rf"```{re.escape(lang)}[ \t]*\r?\n(.*?)```", text, re.S)


def parse(text, schema):
    options = {o.lower(): o for o in schema["options"]}
    opt = "|".join(re.escape(o) for o in schema["options"])
    plain = re.sub(r"[*_`]", "", text)                         # **pretraining:** B  ->  pretraining: B
    choice = re.search(rf"^\s*{re.escape(schema['choice'])}\s*:\s*({opt})\b", plain, re.M | re.I)
    line = re.search(rf"^\s*{re.escape(schema['probabilities'])}\s*:(.*)$", plain, re.M | re.I)
    probs = {}
    for k, v in re.findall(rf"\b({opt})\s*[=:]\s*(\d*\.?\d+)", line.group(1) if line else "", re.I):
        probs.setdefault(options[k.lower()], float(v))

    problems = []
    if not choice:
        problems.append(f"no '{schema['choice']}: <option>' line")
    if not line:
        problems.append(f"no '{schema['probabilities']}:' line")
    elif missing := [o for o in schema["options"] if o not in probs]:
        problems.append(f"no probability for {missing}")
    elif abs(sum(probs.values()) - 1) > 0.01:
        problems.append(f"probabilities sum to {sum(probs.values()):.3f}")
    return {"choice": options[choice.group(1).lower()] if choice else None,
            "probabilities": probs, "problems": problems}
