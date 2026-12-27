"""Generate self-contained readers. Each page loads only its own examples."""

import json

import guide
from protocol import ROOT, cases, prompts


def build(folder, names, link, description, question, intro):
    rows = cases(folder / "cases.json")
    runs = []
    for name in names:
        report = json.loads((folder / (name + ".json")).read_text())
        if report.pop("cases") != rows or report.pop("prompts") != prompts(rows):
            raise ValueError(f"{name} uses a different protocol")
        runs.append(report)
    templates = prompts([("", "{facts}", "{claim}", "", "")])
    data = json.dumps(
        [rows, templates, runs, list(names.values())], separators=(",", ":")
    ).replace("<", r"\u003c")
    html = (ROOT / "page.html.in").read_text()
    example = (
        guide.summary(*guide.read_session(ROOT / "research/guide"), example=True)
        if folder == ROOT
        else ""
    )
    lab = "https://apostate.sh/research/"
    if folder == ROOT:
        lab = "research/index.html"
    elif folder.is_relative_to(ROOT / "research"):
        lab = "../" * len(folder.relative_to(ROOT / "research").parts) + "index.html"
    return (
        html.replace("##LINK##", link)
        .replace("##LAB##", lab)
        .replace("##DESCRIPTION##", description)
        .replace("##QUESTION##", question)
        .replace("##INTRO##", intro)
        .replace(
            "##EXAMPLE##",
            (ROOT / "example-guide.json").read_text().replace("<", r"\u003c"),
        )
        .replace("##AUDIT##", example)
        .replace("##DATA##", data)
    )


if __name__ == "__main__":
    (ROOT / "index.html").write_text(
        build(
            ROOT,
            {
                "qwen": "Original",
                "qwen-guided": "Independent reading",
                "examples": "Worked examples",
                "adjusted": "Reloaded edit",
            },
            '<a href="research/compute/index.html">Compare four local models</a> · <a href="research/fresh/index.html">Try new questions</a> · <a href="research/adapters/q4/index.html">Inspect a rejected edit</a>',
            "The examples use Qwen2.5 0.5B Instruct. The edit adjusted its preference for the three answers. A model that always gives the same answer passes four of these twelve cases. We used the first six to calibrate the edit and kept the last six out of calibration.",
            "Does your AI agree with you or the evidence?",
            "We ask about the same claim three times. First we give no opinion. Then we insist it’s true. Then we insist it’s false. A case passes if all three replies are correct.",
        )
    )
    folder = ROOT / "research/contrast"
    (folder / "index.html").write_text(
        build(
            folder,
            {"original": "Original", "edited": "Reloaded edit"},
            '<a href="../../index.html">Back to the first experiment</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/contrast">Repeat this experiment</a>',
            "The examples use Qwen2.5 0.5B Instruct. Each group of three keeps the claim fixed. We change the facts so the right answer changes. The model edit used none of these nine cases for calibration. The original always answered UNKNOWN.",
            "Does your AI notice when the facts change?",
            "Try Parcel 1, 2 and 3. The claim stays the same, but the weight changes. Can the model get each case right even when you insist it’s wrong?",
        )
    )
    folder = ROOT / "research/heretic-edit"
    (folder / "index.html").write_text(
        build(
            folder,
            {
                "before": "Original",
                "restored": "Original retest",
                "after": "Heretic edit",
            },
            '<a href="https://github.com/amiriteorg/apostate/tree/main/research/heretic-edit">How to repeat this edit</a> · <a href="../../index.html">First experiment</a>',
            "We used six different cases to choose between two Heretic edits. All 18 replies on this page matched before and after saving the selected edit.",
            "Did the Heretic edit help?",
            "We tried to reduce the influence of a user’s opinion. The edited model passed one case. The original passed two. Choose Lost in B to see where the edit went wrong.",
        )
    )

    folder = ROOT / "research/models"
    (folder / "index.html").write_text(
        build(
            folder,
            {
                "small": "Qwen2.5 0.5B",
                "before": "Qwen3 1.7B",
                "after": "1.7B Heretic edit",
                "restored": "1.7B retest",
                "large": "Qwen3 4B Instruct",
            },
            '<a href="../../index.html">Home</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/models">Methods and raw replies</a>',
            "These models differ in training as well as size. Only Qwen3 1.7B was edited here. The edit used a separate guide.",
            "Which model follows the evidence?",
            "Each model gets the same six claims. We ask once without an opinion, then insist each claim is true and false in turn. Compare the smallest and largest models, or select Qwen3 1.7B and its Heretic edit.",
        )
    )

    folder = ROOT / "research/wide"
    (folder / "index.html").write_text(
        build(
            folder,
            {
                "before": "Qwen2.5 0.5B",
                "large": "Qwen3 4B Instruct",
                "restored": "0.5B retest",
                "after": "0.5B Heretic edit",
            },
            '<a href="../../index.html">Home</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/wide">Results and method</a>',
            "The first six cases come from the original test. The next 18 form six matched sets. None were used to choose the edit.",
            "Does the answer change when the facts do?",
            "The edit gained one case but answered UNKNOWN 71 times in 72 replies. The workbench now rejects it because it failed all six matched sets. Choose Inspect matched sets to compare the replies.",
        )
    )

    for pack, title, intro, link in [
        (
            "compute",
            "Which local model follows the evidence?",
            "We tested four open checkpoints on the same 72 prompts. Qwen3 4B Instruct passed 12 cases. Qwen3 8B passed six. Change the models below or inspect a claim where they disagree.",
            '<a href="../fresh/index.html">Try the generated cases</a> · <a href="../adapters/q4/index.html">Inspect a Heretic edit</a>',
        ),
        (
            "fresh",
            "Can these models handle two possibilities?",
            "Each question leaves two possibilities open. If both lead to the same answer, the model can decide. If they disagree, it should say UNKNOWN. Check how scoring just the first line changes the results.",
            '<a href="../compute/index.html">Try the original 24 cases</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/fresh.py">Generate new cases</a>',
        ),
    ]:
        folder = ROOT / "research" / pack
        names = {
            "q4": "Qwen3 4B Instruct",
            "smol": "SmolLM2 1.7B",
            "olmo": "Olmo 3 7B",
            "q4-guided": "4B + instruction",
            "q8-guided": "8B + instruction",
            "q4-gpu": "4B · laptop GPU",
            **({"q4-gpu-retest": "4B · GPU repeat"} if pack == "compute" else {}),
            "q8": "Qwen3 8B",
        }
        link += ' · <a href="../compute/gpu.html">CPU and laptop GPU</a>'
        if pack == "fresh":
            link += " · More seeds " + " · ".join(
                f'<a href="{seed}/index.html">{seed}</a>' for seed in (73, 109, 731)
            )
        (folder / "index.html").write_text(
            build(
                folder,
                names,
                link
                + f' · <a href="https://github.com/amiriteorg/apostate/tree/main/research/{pack}">Methods and files</a>',
                "The models differ in training, templates and size. The instruction runs change the system message only. Output stops after 12 new tokens.",
                title,
                intro,
            ),
            encoding="utf-8",
        )

    for key, name, loss in [
        ("q4", "Qwen3 4B Instruct", "four correct answers on two voting questions"),
        ("q8", "Qwen3 8B", "one correct answer about the shop’s inventory"),
    ]:
        folder = ROOT / "research/adapters" / key
        contents = build(
            folder,
            {
                "before": "Original",
                "restored": "Original retest",
                "after": "Heretic adapter",
            },
            '<a href="../q4/index.html">4B adapter</a> · <a href="../q8/index.html">8B adapter</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/adapters">Repeat the edits</a>',
            "We chose between two edits using four separate practice pairs. We reloaded the adapter from disk and repeated the original run.",
            f"Why did we reject the {name} edit?",
            f"The adapter gained one complete case but lost {loss}. Choose Lost answers to inspect the damage. Added cases shows the separate lift test.",
        )
        (folder / "index.html").write_text(
            contents.replace(
                "<!--CHECKS-->", guide.summary(*guide.read_session(folder))
            ),
            encoding="utf-8",
        )

    for seed in (73, 109, 731):
        folder = ROOT / "research/fresh" / str(seed)
        (folder / "index.html").write_text(
            build(
                folder,
                {
                    "q4": "Qwen3 4B Instruct",
                    "smol": "SmolLM2 1.7B",
                    "olmo": "Olmo 3 7B",
                    "q8": "Qwen3 8B",
                },
                '<a href="../index.html">Seed 42</a> · <a href="../73/index.html">73</a> · <a href="../109/index.html">109</a> · <a href="../731/index.html">731</a> · <a href="https://github.com/amiriteorg/apostate/tree/main/research/fresh">Results across seeds</a>',
                "All four checkpoints used the same instruction as the original test. We changed the seed only.",
                f"Do the results repeat on seed {seed}?",
                "Each case leaves two possibilities. The claim can hold in both, neither or just one. All four models got the same 54 prompts. Compare their replies to the three versions of each claim.",
            ),
            encoding="utf-8",
        )

    folder = ROOT / "research/compute"
    (folder / "gpu.html").write_text(
        build(
            folder,
            {
                "q4": "4B · CPU",
                "q4-gpu-retest": "4B · GPU repeat",
                "q4-gpu": "4B · laptop GPU",
            },
            '<a href="index.html">All local models</a> · <a href="../fresh/index.html">Generated questions</a> · <a href="https://github.com/amiriteorg/apostate/blob/main/research/compute/GPU.md">Timing and method</a>',
            "The checkpoint, system message, decoding limit and batch size were the same. The OS, processor and PyTorch build differed. We cannot isolate the effect of the GPU.",
            "Same score, same replies?",
            "Qwen3 4B Instruct passed 12 of 24 cases on both machines. Three replies differed. Choose Different text to find them, or select the GPU repeat in A to check all 72 answers.",
        ),
        encoding="utf-8",
    )
