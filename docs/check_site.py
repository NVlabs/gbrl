"""Check the publishable Sphinx output before updating GitHub Pages."""
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            elif key in ("href", "src", "action") and value:
                self.links.add(value)


def check_site(root):
    pages = {path: Page(path) for path in root.rglob("*.html")}
    home = pages[root / "index.html"]
    # A successful default Sphinx build can still omit the custom layout.
    for link in ("_static/forest.js", "tutorial.html", "split_rl.html", "examples.html"):
        if link not in home.links:
            raise SystemExit(f"Missing homepage link or asset: {link}")
    for page in ("models/actor_critic.html", "learners/cost_actor_critic.html",
                 "searchindex.js", "_static/site.css", "_static/site.js"):
        if not (root / page).is_file():
            raise SystemExit(f"Missing site file: {page}")

    errors = []
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if not target.is_relative_to(root) or not target.is_file():
                errors.append(f"{path.relative_to(root)}: missing file {link}")
            elif target in pages and url.fragment and unquote(url.fragment) not in pages[target].ids:
                errors.append(f"{path.relative_to(root)}: missing anchor {link}")
    if errors:
        raise SystemExit("\n".join(sorted(errors)))

    tutorial = pages[root / "tutorial.html"]
    downloads = [link for link in tutorial.links if link.endswith("/tutorial.ipynb")]
    notebook = Path(__file__).resolve().parents[1] / "tutorial.ipynb"
    if len(downloads) != 1 or (root / downloads[0]).read_bytes() != notebook.read_bytes():
        raise SystemExit("Tutorial download is missing or differs from tutorial.ipynb")
    print(f"Checked {len(pages)} pages and the notebook download.")


if __name__ == "__main__":
    check_site(Path(sys.argv[1]).resolve())
