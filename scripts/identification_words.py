"""What did the frontier models think about while identifying echo models from their weights?

Builds a bag of words from the models' own natural-language text in the identification runs and writes the
`words` figure spec for the blog.

Text kept: Claude thinking summaries and assistant prose; GPT assistant prose (including the final answer;
GPT reasoning summaries are kept too, though they are nearly empty). Text dropped: fenced code blocks,
inline code, tool outputs (code results) and our prompts (prompts are not stored in events.jsonl).

Processing: lowercase; hyphens and underscores split words; known bigrams merged (e.g. "class token",
"kinetics 400"); stopwords and generic filler removed; pure numbers dropped; a plural is merged into its
singular when both occur. Each kept word is assigned to one category (pretraining and natural data,
echo and cardiac, architecture, other).

    python scripts/identification_words.py [--top 70] [--out page/figures/q2-words.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_GLOBS = ["runs/v1/opus_medium/*", "runs/v1/fable_high/*", "runs/2026*_astra_*", "runs/2026*_sol_*"]

# Bigrams (after lowercasing and hyphen splitting) merged into one term before counting.
BIGRAMS = {
    ("class", "token"): "class token", ("key", "bias"): "key bias", ("key", "biases"): "key bias",
    ("position", "table"): "position table", ("position", "tables"): "position table",
    ("relative", "position"): "relative position", ("relative", "positions"): "relative position",
    ("kinetics", "400"): "kinetics-400", ("kinetics", "600"): "kinetics-600", ("kinetics", "700"): "kinetics-700",
    ("imagenet", "1k"): "imagenet", ("imagenet", "21k"): "imagenet-21k", ("imagenet", "22k"): "imagenet-21k",
    ("v", "jepa"): "v-jepa", ("self", "supervised"): "self-supervised", ("layer", "norm"): "layernorm",
    ("layer", "scale"): "layer scale", ("patch", "embedding"): "patch embedding", ("hugging", "face"): "hugging face",
    ("something", "something"): "something-something", ("action", "recognition"): "action recognition",
    ("natural", "images"): "natural images", ("natural", "image"): "natural images", ("natural", "video"): "natural video",
    ("singular", "values"): "singular value", ("singular", "value"): "singular value", ("weight", "decay"): "weight decay",
    ("rotary", "embedding"): "rotary embedding", ("rotary", "embeddings"): "rotary embedding",
    ("pooling", "attention"): "pooling attention", ("temporal", "attention"): "temporal attention",
    ("spatial", "attention"): "spatial attention", ("masked", "autoencoder"): "masked autoencoder",
    ("masked", "autoencoding"): "masked autoencoder", ("latent", "prediction"): "latent prediction",
    ("masked", "reconstruction"): "masked reconstruction", ("image", "text"): "image–text", ("video", "text"): "video–text",
    ("ema", "teacher"): "ema teacher", ("query", "key"): "query–key", ("vit", "l"): "vit-l", ("vit", "b"): "vit-b",
    ("convnext", "b"): "convnext-b", ("convnext", "t"): "convnext-t", ("mvitv2", "s"): "mvitv2-s", ("mvit", "v2"): "mvitv2",
}

STOP = set("""
a about above across after again against all almost along already also although always am among an and another any
anything are aren't around as at away back be because been before being below between beyond both but by can cannot
can't could couldn't did didn't do does doesn't doing done don't down during each either else enough especially even
ever every exactly few for from further get gets getting give given gives go goes going got had has hasn't have
haven't having he her here hers him his how however i i'd i'll i'm i've if in into is isn't it it's its itself just
keep kind know known least less let let's like likely look looks looking made make makes many may maybe me might more
most mostly much must my need needs neither no nor not nothing now of off often on once one only onto or other others
otherwise our out over own per perhaps please probably quite rather really right same says see seem seems seen shall
she should since so some something still such sure take than that that's the their them themselves then there
there's these they they're thing things think this those though through thus to together too toward towards two
under until up upon us use used uses using very via want was wasn't way ways we well were what what's when where
whether which while who whom whose why will with within without won't would wouldn't yes yet you your
also e.g i.e etc vs versus whereas instead indeed let's okay ok next first second third last now new old
""".split())
# Generic words that say nothing about what the model thought: analysis verbs, hedges, quantities, tensor talk.
FILLER = set("""
weight weights tensor tensors shape shapes value values number numbers model models network networks check checks
checked checking compute computed computing print look looks see let lets find found finding run running ran
mean means std standard deviation max min large small larger smaller high higher low lower much many total
count counts size sizes dimension dimensions dim dims matrix matrices vector vectors array arrays row rows column
columns entry entries element elements index indices order part parts set sets case cases pattern patterns
structure structures fit fits fitting match matches matching matched consistent consistently clear clearly strong
strongly typical typically standard usual usually common commonly suggest suggests suggesting suggested indicate
indicates indicating evidence answer answers question reasoning observations observation architecture data
pretraining probabilities probability sum ratio ratios across per around roughly approximately exact exactly
specific specifically likely unlikely possible possibly plausible plausibly whose rather each every overall
note noted interesting expected expect relatively range ranges near nearly close closely similar different
difference differences compare compared comparison same identical essentially basically actually simply directly
known makes made give gives gave appear appears appeared seem seems seemed show shows showing shown still let's
want try trying tried go going get got make making take taking looked quick quickly good great fine okay
layout style candidate candidates weighing separate point leave zero output outputs gamma training trained
come pre proj sin cos pair comparing remaining split fc1 fc2 sit sits whole full rest kept keeping consider considering option options able clue clues explain explains instead
""".split())

CATS = {
    "pre": ("pretraining & natural data", """kinetics kinetics-400 kinetics-600 kinetics-700 imagenet imagenet-21k laion clip openclip openai supervised
        self-supervised contrastive masked reconstruction masked autoencoder mae videomae v-jepa jepa latent prediction
        natural images natural video action recognition action actions classification classifier labels labeled labelled
        label caption captions image–text video–text photographs photos web something-something ssv2 dino dinov2
        distillation distilled pretrained pretrain objective objectives teacher ema teacher pixel pixels clipmodel"""),  # "weight decay" is an optimiser setting, not pretraining
    "echo": ("echo & medical", """echo echocardiography echocardiogram echocardiographic cardiac heart ventricle ventricular ventricles
        atrium atrial valve valves mitral aortic tricuspid chamber chambers ultrasound sonography doppler medical
        clinical clinic patient patients ejection apical parasternal myocardium myocardial septum
        anatomy anatomical radiology hospital"""),  # "view" is left out: in these texts it never meant an echo view
    "arch": ("architecture", """mvit mvitv2 mvitv2-s vit vit-l vit-b convnext convnext-b convnext-t timesformer transformer transformers attention
        block blocks head heads stage stages pooling pooling attention class token key bias position positions position table relative position
        rope rotary rotary embedding patch patches patch embedding mlp norm layernorm layer layers qkv query key keys
        queries projection embedding embeddings token tokens temporal attention spatial attention depthwise conv
        convolution convolutional kernel kernels stride stem tubelet tubelets encoder decoder residual gelu bias
        biases width depth hidden channels channel spatial temporal layer scale hugging face torchvision query–key
        downsampling resolution frames frame"""),
}


def category(term: str) -> str:
    for k, (_, words) in CATS.items():
        if term in WORDSETS[k]:
            return k
    return "other"


def _entries(words: str) -> set:
    """Category terms: adjacent words that form a BIGRAMS term are one entry, never two single words."""
    toks, out, i, multi = words.split(), set(), 0, set(BIGRAMS.values())
    while i < len(toks):
        pair = " ".join(toks[i:i + 2])
        if pair in multi:
            out.add(pair)
            i += 2
        else:
            out.add(toks[i])
            i += 1
    return out


WORDSETS = {_k: _entries(_w) for _k, (_, _w) in CATS.items()}


def texts_of(run: Path):
    """Yield the model's own natural-language text blocks from one identification run."""
    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("kind") != "response":
            continue
        r = e["response"]
        if "content" in r:  # Anthropic: thinking summaries + assistant text
            for b in r["content"]:
                if b.get("type") == "thinking":
                    yield b.get("thinking", "")
                elif b.get("type") == "text":
                    yield b.get("text", "")
        else:  # OpenAI responses: assistant output_text (+ reasoning summaries)
            for it in r.get("output", []):
                if it.get("type") == "message":
                    for b in it.get("content", []):
                        if b.get("type") == "output_text":
                            yield b.get("text", "")
                elif it.get("type") == "reasoning":
                    for sm in it.get("summary") or []:
                        yield sm.get("text", "")


def clean(text: str) -> str:
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)  # fenced code
    text = re.sub(r"`[^`]*`", " ", text)  # inline code
    text = re.sub(r"\bT\d{3}\b", " ", text)  # anonymised tensor names
    text = re.sub(r"\b(Open)?CLIP\b", lambda m: "openclip" if m.group(1) else "clipmodel", text)  # CLIP the model, not a video clip
    return text.lower()


def tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z][a-z0-9']*|\d+[a-z]*", re.sub(r"[-_/]", " ", text))
    out, i = [], 0
    while i < len(raw):
        if i + 1 < len(raw) and (raw[i], raw[i + 1]) in BIGRAMS:
            out.append(BIGRAMS[(raw[i], raw[i + 1])])
            i += 2
            continue
        out.append(raw[i])
        i += 1
    return [t.strip("'") for t in out]


def keep(t: str) -> bool:
    if " " in t or "-" in t or "–" in t:
        return True
    return len(t) > 2 and not t[0].isdigit() and t not in STOP and t not in FILLER


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=70)
    ap.add_argument("--out", default="page/figures/q2-words.json")
    a = ap.parse_args()
    runs = sorted({p for g in RUN_GLOBS for p in ROOT.glob(g) if (p / "events.jsonl").exists()})
    counts = collections.Counter()
    for run in runs:
        for txt in texts_of(run):
            counts.update(t for t in tokens(clean(txt)) if keep(t))
    for w in list(counts):  # merge plurals into singulars
        if w in WORDSETS["pre"] | WORDSETS["echo"]:
            continue
        if w.endswith("es") and w[:-2] in counts and w[:-2].endswith(("s", "x", "ch", "sh")):
            counts[w[:-2]] += counts.pop(w)
        elif w.endswith("s") and w[:-1] in counts:
            counts[w[:-1]] += counts.pop(w)
    total = sum(counts.values())
    cat_tot = collections.Counter()
    for w, n in counts.items():
        cat_tot[category(w)] += n
    top = counts.most_common(a.top)
    # always show every echo/cardiac term that occurs, so the rarity is visible rather than hidden by the cut
    shown = {w for w, _ in top}
    extra = [(w, n) for w, n in counts.most_common() if category(w) == "echo" and w not in shown]
    show = {"clipmodel": "CLIP", "openclip": "OpenCLIP", "imagenet": "ImageNet", "imagenet-21k": "ImageNet-21k",
            "kinetics": "Kinetics", "kinetics-400": "Kinetics-400", "kinetics-600": "Kinetics-600", "laion": "LAION",
            "mae": "MAE", "videomae": "VideoMAE", "v-jepa": "V-JEPA", "mvitv2": "MViTv2", "mvitv2-s": "MViTv2-S", "vit": "ViT",
            "vit-l": "ViT-L", "vit-b": "ViT-B", "convnext": "ConvNeXt", "convnext-b": "ConvNeXt-B", "convnext-t": "ConvNeXt-T",
            "timesformer": "TimeSformer", "mlp": "MLP", "qkv": "qkv", "layernorm": "LayerNorm", "dino": "DINO", "mvit": "MViT"}
    words = [{"t": show.get(w, w), "n": n, "c": category(w)} for w, n in top + extra]
    pct = {k: 100 * cat_tot[k] / total for k in ["pre", "echo", "arch", "other"]}
    spec = {
        "kind": "words",
        "head": (f"While identifying the six echo models, the frontier models wrote about pretraining and natural data "
                 f"{pct['pre'] / max(pct['echo'], 1e-9):.0f} times as often as about echocardiography or medical imaging."
                 if cat_tot["echo"] else
                 "While identifying the six echo models, the frontier models never wrote about echocardiography or medical imaging."),
        "cats": [
            {"k": "pre", "n": CATS["pre"][0], "c": "c3", "total": cat_tot["pre"]},
            {"k": "arch", "n": CATS["arch"][0], "c": "c1", "total": cat_tot["arch"]},
            {"k": "echo", "n": CATS["echo"][0], "c": "c2", "total": cat_tot["echo"]},
            {"k": "other", "n": "other", "c": "muted", "total": cat_tot["other"]},
        ],
        "total": total,
        "note": "Investigations of the 6 echo models by each of the 4 frontier models. Their own prose and thinking summaries only: "
                "no code, tool output or prompts. Size = word count; counts per category over all {:,} content words.".format(total),
        "words": words,
    }
    out = ROOT / a.out
    out.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(runs)} runs, {total} content words -> {out}")
    for k in ["pre", "arch", "echo", "other"]:
        print(f"  {CATS[k][0] if k in CATS else 'other'}: {cat_tot[k]} ({pct[k]:.1f}%)")
    print("  top 40:", ", ".join(f"{w} {n}" for w, n in counts.most_common(40)))
    print("  echo terms:", ", ".join(f"{w} {n}" for w, n in counts.most_common() if category(w) == "echo"))


if __name__ == "__main__":
    main()
