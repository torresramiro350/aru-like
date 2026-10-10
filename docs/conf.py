# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "aru-like"
copyright = "2025, Ramiro Torres-Escobedo"
author = "Ramiro Torres-Escobedo"
release = "0.1.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode", "breathe"]

breathe_projects = {"top_hat_smooth": "./doxygen/xml"}
breathe_default_project = "top_hat_smooth"
primary_domain = "py"
highlight_language = "python"

autodoc_default_options = {"members": True, "no-index": True}


templates_path = ["_templates"]
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = "pydata_sphinx_theme"
html_theme = "shibuya"
html_theme_options = {
    "accent_color": "violet",
    "page_layout": "default",
    "color_mode": "auto",
    "dark_code": True,
    "github_url": "https://github.com/torresramiro350/aru-like",
}
