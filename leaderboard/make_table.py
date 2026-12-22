"""Build the README leaderboard table from leaderboard/<model>/{summary.json,per_language.csv}.

    python leaderboard/make_table.py           # print the table
    python leaderboard/make_table.py --write   # replace the table in README.md

To add a model, put its score.py results in leaderboard/<model>/ (plus the `supported` column in
per_language.csv), add it to MODELS, and run with --write.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"
START, END = "<!-- leaderboard:start -->", "<!-- leaderboard:end -->"

# folder -> (display name, link: the HF model card if the weights are public, else the vendor's model docs)
MODELS = {
    "higgs_tts_3_1": ("Higgs TTS 3.1", "https://docs.boson.ai/models/higgs-tts/overview"),
    "higgs_tts_3": ("Higgs TTS 3", "https://docs.boson.ai/models/higgs-tts/overview"),
    "omnivoice": ("OmniVoice", "https://huggingface.co/k2-fsa/OmniVoice"),
    "inworld_tts_2": ("Inworld TTS-2", "https://docs.inworld.ai/tts/tts-models"),
    "fish_s3_pro": ("Fish S3 Pro", "https://docs.fish.audio/developer-guide/models-pricing/models/s3-pro"),
    "voxtream3": ("VoXtream3", "https://huggingface.co/herimor/voxtream3"),
    "fish_drama_3": ("Fish Drama 3", "https://huggingface.co/fishaudio/drama-3"),
    "zonos3_mini": ("ZONOS3-Mini", "https://huggingface.co/Zyphra/ZONOS3-Mini"),
    "voxtral_tts_3": ("Voxtral TTS 3 (Preview)", "https://docs.mistral.ai/models/voxtral-mini-tts-3-0"),
    "fish_s2_pro": ("Fish S2 Pro", "https://huggingface.co/fishaudio/s2-pro"),
    "sonic_3_6": ("Cartesia Sonic 3.6", "https://docs.cartesia.ai/build-with-cartesia/tts-models/latest"),
    "fish_s2_1_pro": ("Fish S2.1 Pro", "https://docs.fish.audio/developer-guide/models-pricing/models-overview"),
    "voxcpm2": ("VoxCPM2", "https://huggingface.co/openbmb/VoxCPM2"),
    "qwen3_tts_1_7b": ("Qwen3-TTS 1.7B", "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
}

# (header, value getter, format, lower is better)
COLUMNS = [
    ("WER/CER ↓ All", lambda s: s["All"]["wer_c100"], "{:.2f}", True),
    ("Tier 1 ↓", lambda s: s["Tier 1"]["wer_c100"], "{:.2f}", True),
    ("Tier 2 ↓", lambda s: s["Tier 2"]["wer_c100"], "{:.2f}", True),
    ("SIM ↑", lambda s: s["All"]["sim"], "{:.3f}", False),
]


def table() -> str:
    rows = []
    for folder, (name, url) in MODELS.items():
        summary = json.loads((HERE / folder / "summary.json").read_text())
        with open(HERE / folder / "per_language.csv", newline="") as f:
            n_supported = sum(r["supported"] == "1" for r in csv.DictReader(f))
        rows.append((f"[{name}]({url})", n_supported, [get(summary) for _, get, _, _ in COLUMNS]))
    rows.sort(key=lambda r: r[2][0])

    best = [(min if lower else max)(r[2][i] for r in rows)
            for i, (_, _, _, lower) in enumerate(COLUMNS)]
    lines = ["| # | Model | Langs supported | " + " | ".join(c[0] for c in COLUMNS) + " |",
             "|---|---|---|" + "---|" * len(COLUMNS)]
    for rank, (model, n_supported, vals) in enumerate(rows, 1):
        cells = []
        for v, b, (_, _, fmt, _) in zip(vals, best, COLUMNS):
            cells.append(f"**{fmt.format(v)}**" if fmt.format(v) == fmt.format(b) else fmt.format(v))
        lines.append(f"| {rank} | {model} | {n_supported} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    t = table()
    if "--write" not in sys.argv:
        print(t)
        sys.exit()
    text = README.read_text()
    head, rest = text.split(START)
    _, tail = rest.split(END)
    README.write_text(f"{head}{START}\n{t}\n{END}{tail}")
    print(f"updated {README}")
