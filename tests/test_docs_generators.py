"""The docs generators in ``docs/``: the README copy, the command page and the glossary page.

They run inside the Sphinx build; these tests pin the cases kremetart's own sources do not exercise
(reference-style links, command groups, positional arguments, help panels, custom parsers,
glossary sections), which the shared autodocs copies rely on.
"""

import sys
from pathlib import Path
from typing import Annotated, NewType

import typer

sys.path.insert(0, str(Path(__file__).parents[1] / "docs"))
import command_page  # noqa: E402  (lives in docs/, outside the package)
import glossary_page  # noqa: E402
import readme_page  # noqa: E402

REPO = "https://github.com/owner/name"


def test_readme_links_point_at_the_repository(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "See [the CLI](./src/pkg/cli.py), [docs](https://example.org), [up](#usage) and ![logo](img/logo.png).\n"
        "Also [source][src] and ![diagram][fig].\n\n"
        "[src]: src/pkg/core.py\n"
        "[fig]: <docs/fig.svg>\n"
        "[web]: https://example.org/page\n",
        encoding="utf-8",
    )
    text = readme_page.render(readme, REPO)
    assert f"[the CLI]({REPO}/blob/main/src/pkg/cli.py)" in text
    assert f"![logo]({REPO}/raw/main/img/logo.png)" in text
    assert "[docs](https://example.org)" in text
    assert "[up](#usage)" in text
    assert f"[src]: {REPO}/blob/main/src/pkg/core.py" in text
    assert f"[fig]: <{REPO}/raw/main/docs/fig.svg>" in text
    assert "[web]: https://example.org/page" in text


def _group_app() -> typer.Typer:
    app = typer.Typer()

    @app.callback()
    def main(config: Annotated[Path, typer.Option(help="Config file.")]) -> None:
        """Tools."""

    @app.command()
    def run(
        target: Annotated[str, typer.Argument(help="What to run.")],
        extras: Annotated[list[str] | None, typer.Argument(help="Extra inputs.")] = None,
        level: Annotated[int, typer.Option(help="Level.")] = 1,
    ) -> None:
        """Run a target."""

    @app.command()
    def show() -> None:
        """Show state."""

    return app


def test_command_page_documents_group_options_and_arguments() -> None:
    page = command_page.render(_group_app(), "tool")
    assert "| `tool run` | Run a target. |" in page
    # The group's own (required) option appears before its commands' sections.
    assert "tool --config <config> COMMAND [ARGS]..." in page
    assert page.index("`--config` `PATH`") < page.index("## `tool run`")
    # Required, optional and repeated arguments read differently in usage.
    assert "tool run [OPTIONS] <target> [<extras>...]" in page
    assert "| `level` |" not in page and "`--level` `INTEGER` | `1` |" in page


Folder = NewType("Folder", Path)


def _parse_folder(value: str) -> Folder:
    return Folder(Path(value))


def _panel_app() -> typer.Typer:
    app = typer.Typer()

    @app.command()
    def fit(
        source: Annotated[Folder, typer.Option(parser=_parse_folder, help="Input.", rich_help_panel="Input")],
        order: Annotated[int, typer.Option(help="Order.", rich_help_panel="Fitting")] = 2,
        verbose: Annotated[bool, typer.Option(help="Chatty.")] = False,
    ) -> None:
        """Fit a model."""

    return app


def test_command_page_groups_options_by_help_panel() -> None:
    page = command_page.render(_panel_app(), "fit")
    # A custom parser is named after the annotation, not the parser function.
    assert "| `--source` `FOLDER` | *required* | Input. |" in page
    assert "PARSE" not in page
    # One table per panel, in order of first appearance; options without a panel go under "Options".
    assert page.index("## Input") < page.index("## Fitting") < page.index("## Options")
    assert "| `--order` `INTEGER` | `2` | Order. |" in page
    assert "## Required" not in page


def test_glossary_keeps_terms_and_drops_avoid_lines(tmp_path: Path) -> None:
    glossary = tmp_path / "GLOSSARY.md"
    glossary.write_text(
        "# Glossary\n\nTerms used here.\n\n## Language\n\n### Imaging\n\n"
        "**Snapshot**:\nOne correlator dump.\n_Avoid_: frame\n\n"
        "**Pipe | line**:\nA chain of stages.\n",
        encoding="utf-8",
    )
    page = glossary_page.render(glossary)
    assert page.startswith("# Glossary\n")
    assert "## Imaging" in page
    assert "| **Snapshot** | One correlator dump. |" in page
    assert "frame" not in page
    assert "| **Pipe \\| line** | A chain of stages. |" in page
