"""Configuration file for the Sphinx documentation builder.

For the full list of built-in configuration values, see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "profiterol"
copyright = "2026, Luca Di Mascolo"
author = "Luca Di Mascolo"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
]

templates_path = ["_templates"]
exclude_patterns = []

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Napoleon: numpy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_attr_annotations = True
napoleon_custom_sections = [("Nuisance parameters", "params_style")]

# Autodoc
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_mock_imports = ["sherpa", "nautilus", "matplotlib"]

myst_enable_extensions = [
    "amsmath",
    "dollarmath",
    "colon_fence",
]
myst_heading_anchors = 3

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_title = "profiterol"

pygments_style = "catppuccin-latte"
pygments_dark_style = "catppuccin-mocha"

html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#8C4A2F",
        "color-brand-content": "#8C4A2F",
        "color-brand-visited": "#8C4A2F",
        "color-background-border": "transparent",
        "color-inline-code-background": "#EFF1F5",
        "color-sidebar-search-border": "transparent",
        "color-sidebar-background": "var(--color-background-primary)",
    },
    "dark_css_variables": {
        "color-brand-primary": "#E6A57E",
        "color-brand-content": "#E6A57E",
        "color-brand-visited": "#E6A57E",
        "color-background-border": "transparent",
        "color-inline-code-background": "#1E1E2E",
        "color-sidebar-search-border": "transparent",
        "color-sidebar-background": "var(--color-background-primary)",
    },
}
