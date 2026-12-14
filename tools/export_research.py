"""Build light, GitHub-readable notebook views without executing research code."""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main"


def digest(data):
    return hashlib.sha256(data).digest()


def fold(title, language, body):
    fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", body)), default=0))
    return (f"<details><summary>{title}</summary>\n\n"
            f"{fence}{language}\n{body.rstrip()}\n{fence}\n\n</details>")


def render(notebook, number):
    images = {digest(p.read_bytes()): p for p in (notebook.parent / "_analysis_img").glob("*.png")}
    cells = json.loads(notebook.read_bytes())["cells"]
    links = (f"[All rounds](../../README.md) · [Round {number} write-up](../ROUND{number}_DESCRIPTION.md)"
             f" · [CSV data](../_source_data/) · [Notebook](research_code.ipynb)"
             f" · [Colab]({REPO}/round{number}/_source_code/research_code.ipynb)")
    parts, contents = [], []
    section = f"Round {number}"
    figure = 0
    for i, cell in enumerate(cells, 1):
        source = "".join(cell["source"]).strip()
        if not source:
            continue
        if cell["cell_type"] == "markdown":
            # The notebooks were originally assembled from several smaller files.
            if re.fullmatch(r"# [^\n]+\.ipynb\s*---", source):
                continue
            source = re.sub(r"^---\s*", "", source)
            source = re.sub(r" {2,}\n", "<br>\n", source)
            for heading in re.finditer(r"^(#{1,4})\s+(.+)$", source, re.M):
                section = heading[2].strip()
                if len(heading[1]) <= 2 and not section.startswith(("Overview", "Round ", "Data Visualization")):
                    label = re.sub(r"^Section [\db]+: ", "", section)
                    contents.append(f"[{label}](#part-{i})")
                    source = f'<a name="part-{i}"></a>\n\n' + source
                    break
            source = re.sub(r"^#{1,3} (Round \d|Part \d)", r"## \1", source, flags=re.M)
            parts.append(source)
            continue
        if cell["cell_type"] != "code":
            raise ValueError(f"Unhandled cell {i} in {notebook}")
        parts.append(fold(f"Cell {i:02d} · Python · {len(source.splitlines())} lines", "python", source))
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                # Refuse stale charts even if the output order or file names change.
                png = base64.b64decode("".join(data["image/png"]))
                path = images.get(digest(png))
                if not path:
                    raise ValueError(f"Missing matching PNG for {notebook}, cell {i}")
                figure += 1
                parts.append(f"![Figure {figure} · {section}](_analysis_img/{path.name})")
            elif "application/vnd.plotly.v1+json" in data:
                parts.append(f"*Interactive Plotly output in [cell {i} of the notebook](research_code.ipynb).*")
            else:
                value = output.get("text", data.get("text/plain"))
                if value is None:
                    raise ValueError(f"Unhandled output in {notebook}, cell {i}")
                text = "".join(value).strip()
                text = re.sub(r"(?i)[a-z]:\\Users\\[^\\\n]+\\", "~/", text)
                text = re.sub(r"(?i)[a-z]:\\(?:[^\\\n]+\\)+([^\n]+\.png)", r"\1", text)
                if text:
                    label = "Diagnostics" if output.get("name") == "stderr" else "Output"
                    parts.append(fold(f"Cell {i:02d} · {label}", "text", text))
    intro = [
        f"# Round {number} · Research notebook",
        links,
        "Expand a cell to read its Python or saved output. Static charts appear inline. "
        "Open the notebook for interactive Plotly figures.",
        "<details><summary>Jump to a section</summary>\n\n- "
        + "\n- ".join(contents) + "\n\n</details>",
    ]
    page = "\n\n".join([*intro, *parts, links])
    return "\n".join(line.rstrip() for line in page.splitlines()) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report stale pages without writing files")
    args = parser.parse_args()
    for number in range(1, 6):
        folder = ROOT / f"round{number}" / "_source_code"
        page = folder / "RESEARCH_CODE.md"
        expected = render(folder / "research_code.ipynb", number)
        if args.check:
            if not page.exists() or page.read_text(encoding="utf-8") != expected:
                raise SystemExit(f"Stale page: {page}")
        else:
            page.write_text(expected, encoding="utf-8", newline="\n")
        print(page.relative_to(ROOT))


if __name__ == "__main__":
    main()
