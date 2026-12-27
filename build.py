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
    return (
        html.replace("##LINK##", link)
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
            '<a href="research/wide/index.html">Try 24 cases</a> · <a href="research/models/index.html">Compare three models</a> · <a href="research/contrast/index.html">Change the evidence</a> · <a href="research/heretic-edit/index.html">Test a Heretic edit</a>',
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
