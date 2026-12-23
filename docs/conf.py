# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from base64 import b64encode
from html import escape
import json
import os
from pathlib import Path
import sys
from textwrap import indent

from docutils import nodes
from sphinx import addnodes

ROOT_PATH = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT_PATH)
sys.path.insert(0, ROOT_PATH + '/gbrl')

with open(ROOT_PATH + '/gbrl/__init__.py') as file_handler:
    __version__ = file_handler.readlines()[21].split('"')[1]

from unittest.mock import MagicMock


class Mock(MagicMock):
    __all__ = []

    @classmethod
    def __getattr__(cls, name):
        return MagicMock()


sys.modules['gbrl.gbrl_cpp'] = Mock()
project = 'GBRL'
copyright = '2024-2026, NVIDIA Corporation'
author = 'Benjamin Fuhrer, Chen Tessler, Gal Dalal'
release = __version__
version = "master (" + __version__ + " )"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# General configuration
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.mathjax',
    'sphinx.ext.githubpages',
    'sphinx.ext.ifconfig',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# File previews can search the index but cannot fetch other pages for excerpts.
html_show_search_summary = not tags.has('offline')
html_theme = 'basic'
html_static_path = ['_static']
html_css_files = ['site.css']
html_js_files = [('site.js', {'defer': 'defer'})]
# Inline the header logo so local previews work without a separate icon
# request and the browser gets a new favicon URL whenever the artwork changes.
tree_icon = (Path(__file__).parent / '_static' / 'mark.svg').read_bytes()
html_context = {'tree_icon_b64': b64encode(tree_icon).decode('ascii')}
pygments_style = 'friendly'

autodoc_mock_imports = [
    "torch",
    "numpy",
    "scipy",
    "sklearn",
    "shap",
]


def render_tutorial(app, docname, source):
    """Embed the notebook without running training during the docs build.

    Markdown cells use paragraphs, double-backtick inline code and headings.
    The first heading is the page title in tutorial.rst.
    """
    if docname != 'tutorial':
        return
    path = Path(ROOT_PATH) / 'tutorial.ipynb'
    app.env.note_dependency(str(path))
    parts = [source[0]]
    for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
        text = ''.join(cell['source']).strip()
        if cell['cell_type'] == 'code':
            parts.append('.. code-block:: python\n\n' + indent(text, '   '))
            for name, alt in cell['metadata'].get('gbrl_plots', {}).items():
                parts.append(f'.. image:: images/{name}.png\n'
                             f'   :class: gradient-plot\n   :alt: {alt}')
        elif cell['cell_type'] == 'markdown':
            if text.startswith('# '):
                text = text.partition('\n')[2].strip()
            elif text.startswith('## '):
                title, _, body = text[3:].partition('\n')
                text = title + '\n' + '-' * len(title) + '\n' + body
            parts.append(text)
    source[0] = '\n\n'.join(parts) + '\n'


def embed_downloads(app, doctree, docname):
    """Browsers ignore download attributes on file:// links to other files."""
    for node in doctree.findall(addnodes.download_reference):
        if 'filename' not in node:
            continue
        _, filename = app.env.relfn2path(node['reftarget'], docname)
        path = Path(filename)
        data = b64encode(path.read_bytes()).decode('ascii')
        link = (
            f'<a class="reference download" download="{escape(path.name)}" '
            f'href="data:application/octet-stream;base64,{data}">'
            f'<code>{escape(node.astext())}</code></a>'
        )
        node.replace_self(nodes.raw('', link, format='html'))


def setup(app):
    if app.tags.has('offline'):
        app.connect('doctree-resolved', embed_downloads)
    app.connect('source-read', render_tutorial)
