# Building the GBRL website

Use Python 3.11 and install the website dependencies from the repository root
with `python -m pip install -r docs/requirements.txt`.

- To reproduce the GitHub Pages build, run
  `python -m sphinx -W -b html -d docs/_build/doctrees docs docs/_build/html`
  and `python docs/check_site.py docs/_build/html` in a clean checkout.
- For a local preview, run `python -m sphinx -W -b html -t offline docs docs/_build/html`
  and open `docs/_build/html/index.html`. The offline build embeds the downloads
  and disables search excerpts because browsers restrict access to other local files.

Edit `tutorial.ipynb` at the repository root to update the tutorial. Use Markdown
paragraphs, double-backtick inline code and second-level headings. Sphinx
renders the cells without executing them. Keep the page title and download
link in `docs/tutorial.rst`.

The scripts in `docs/examples/` are included directly in the guides. To check
all examples and notebook cells, install this branch and Gymnasium in the
same Python environment, then run `python docs/check_examples.py`.

To regenerate the gradient plot and learning curves used in the
Split-RL guide, run `python ../examples/split.py --save` from `docs/images/`.
The website build uses those saved plots without loading the training backend.
For the rendered tutorial, each code cell's optional `gbrl_plots` metadata
maps plot filenames without the `.png` suffix to alternative text.

## Publishing

For pull requests targeting `master`, the workflow builds and checks the
website with read-only permissions. Approving a PR does not deploy it.

Only a push to `master` in NVlabs/gbrl, including a PR merge, triggers
automatic publication. After the checks pass, GitHub Actions uploads the
site, updates the root of `gh-pages` and verifies that the live site's
`revision.txt` matches the source commit. GitHub Pages serves `gh-pages`
from `/`.
