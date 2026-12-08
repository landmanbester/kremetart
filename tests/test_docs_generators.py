"""The docs generators in ``docs/``: the README copy, the command page, the glossary page and the
field tables.

They run inside the Sphinx build; these tests pin the cases kremetart's own sources do not exercise
(reference-style links, command groups, positional arguments, help panels, custom parsers, glossary
sections, docstring field tables), which the shared autodocs copies rely on. The field-table test runs a
small Sphinx build, so it needs the ``docs`` dependency group and skips without it.
"""

import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Annotated, NewType

import pytest
import typer

sys.path.insert(0, str(Path(__file__).parents[1] / "docs"))
import command_page  # noqa: E402  (lives in docs/, outside the package)
import glossary_page  # noqa: E402
import readme_page  # noqa: E402

DOCS = Path(__file__).parents[1] / "docs"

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


_SAMPLE = '''
"""A module for the field-table test."""

from typing import NamedTuple


class Point(NamedTuple):
    """A point.

    Attributes:
        x: Position along x.
        y: Position along y.
    """

    x: float
    y: float


class Grid:
    """A grid.

    Args:
        npix: Number of pixels, as given.

    Attributes:
        npix: Number of pixels.
    """

    def __init__(self, npix: int) -> None:
        self.npix = npix


def scale(point: Point, factor: float) -> Point:
    """Scale a point.

    Args:
        point: The point to scale.
        factor: The scale factor.

    Returns:
        The scaled point.
        It has the same fields:

        - ``x``: the scaled x.
        - ``y``: the scaled y.

    Raises:
        ValueError: If the factor is negative.
    """
    return Point(point.x * factor, point.y * factor)


def describe(label, mode, verbose=False):
    """Describe a label.

    Args:
        label: The label.

            Any text; it is not checked.
        mode: How to describe it:

            - ``short``: one line.
            - ``long``: a paragraph.
        verbose: Whether to say more.

    Returns:
        The description.
    """
    return label


def ident(value):
    """Hand back a value.

    Args:
        value: Anything.

            Handed back as it is.
    """
    return value
'''

# The settings field_tables.py relies on, as in docs/conf.py.
_CONF = """
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "field_tables"]
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True
"""


def _text(element: ET.Element) -> str:
    """The element's text, whitespace collapsed, with a space between its blocks (paragraphs, lists)."""
    blocks = [child for child in element if child.tag in ("paragraph", "bullet_list", "list_item", "block_quote")]
    if blocks:
        return " ".join(_text(block) for block in blocks)
    return " ".join("".join(element.itertext()).split())


def _field_tables(xml: Path) -> dict[str, dict[str, list[list[str]] | str]]:
    """Each documented object's fields: a table as rows of cell texts, any other field as its text."""
    objects = {}
    for desc in ET.parse(xml).iter("desc"):
        name = desc.find("desc_signature").get("ids")
        fields = {}
        for field in desc.find("desc_content").findall("field_list/field"):
            rows = field.findall("field_body/table/tgroup/tbody/row")
            cells = [[_text(entry) for entry in row.findall("entry")] for row in rows]
            fields[_text(field.find("field_name"))] = cells or _text(field.find("field_body"))
        objects[name] = fields
    return objects


def _blocks_in_paragraphs(xml: Path) -> list[str]:
    """Text of every table paragraph that holds a block (a paragraph or a list): invalid in HTML."""
    return [
        _text(paragraph)
        for table in ET.parse(xml).iter("table")
        for paragraph in table.iter("paragraph")
        if any(child.tag in ("paragraph", "bullet_list") for child in paragraph)
    ]


def test_field_tables_render_one_row_per_item(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sphinx_app = pytest.importorskip("sphinx.application", reason="needs the docs dependency group")
    src = tmp_path / "src"
    src.mkdir()
    (src / "autodocs_sample.py").write_text(textwrap.dedent(_SAMPLE).lstrip(), encoding="utf-8")
    (src / "conf.py").write_text(_CONF, encoding="utf-8")
    (src / "index.rst").write_text("Sample\n======\n\n.. automodule:: autodocs_sample\n   :members:\n")
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.syspath_prepend(str(DOCS))
    monkeypatch.delitem(sys.modules, "autodocs_sample", raising=False)
    out = tmp_path / "out"
    app = sphinx_app.Sphinx(src, src, out, out / ".doctrees", "xml", status=None, freshenv=True)
    app.build()
    fields = _field_tables(out / "index.xml")

    scale = fields["autodocs_sample.scale"]
    assert scale["Parameters"] == [["point", "Point", "The point to scale."], ["factor", "float", "The scale factor."]]
    # One row, type and description side by side; a list in the description stays in its cell.
    assert scale["Returns"] == [
        ["Point", "The scaled point. It has the same fields: x: the scaled x. y: the scaled y."]
    ]
    assert "Return type" not in scale
    assert scale["Raises"] == [["ValueError", "If the factor is negative."]]
    # A NamedTuple's fields: one Variables table; the type-only Parameters list for its constructor is dropped.
    point = fields["autodocs_sample.Point"]
    assert point == {"Variables": [["x", "float", "Position along x."], ["y", "float", "Position along y."]]}
    # Parameters with descriptions of their own are kept, even when they repeat a Variables name.
    grid = fields["autodocs_sample.Grid"]
    assert grid["Parameters"] == [["npix", "int", "Number of pixels, as given."]]
    assert grid["Variables"] == [["npix", "", "Number of pixels."]]  # set in __init__: no annotation
    # Untyped parameters get an empty Type cell; a description's later paragraphs stay in its cell, whether
    # the parameter is one of several (a bulleted list) or the only one.
    describe = fields["autodocs_sample.describe"]
    assert describe["Parameters"] == [
        ["label", "", "The label. Any text; it is not checked."],
        ["mode", "", "How to describe it: short: one line. long: a paragraph."],
        ["verbose", "", "Whether to say more."],
    ]
    assert describe["Returns"] == "The description."  # no return type to pair it with: left as text
    assert fields["autodocs_sample.ident"]["Parameters"] == [["value", "", "Anything. Handed back as it is."]]
    # Those paragraphs and lists sit side by side in the cell, never inside another paragraph.
    assert _blocks_in_paragraphs(out / "index.xml") == []
