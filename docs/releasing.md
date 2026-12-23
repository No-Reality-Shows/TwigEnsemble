# Migrating the repository and preparing a PyPI release

## Replace the working tree while preserving Git history

This repository snapshot deliberately excludes `.git/`, build artifacts and
credentials. It is not a Git clone and does not modify any remote repository.

1. In your existing clone, check `git status`. Commit or stash any work you
   need to keep; make a backup before replacing files.
2. Create a working branch: `git switch -c release/v2.2.0`.
3. Extract the supplied archive to a separate folder. Copy **the contents**
   of its top-level project directory into the existing repository root,
   including dotfiles (especially `.github/` and `.gitignore`).
4. After confirming the archival copies are present, remove the old root
   modules so they are not confused with the new package:
   ```bash
   git rm TwigEnsembleClassifier.py TwigEnsembleRegressor.py woe_IV.py
   ```
   Do not delete or replace your existing `.git/` directory.
5. Review your changes (including previously untracked files):
   ```bash
   git add -A
   git diff --cached --stat
   git diff --cached
   ```
   Check for secrets or personal paths in the retained historical source and
   existing Git history before making the repository public.
6. Install and test using the commands below. Commit and push the branch when
   satisfied, then merge via your normal review process.

## Local release checks

Run the following in an activated, preferably clean virtual environment:

```bash
python -m pip install -e ".[dev,numba]"
python -m pytest
python -m build
python -m twine check dist/*
```

For notebooks install `.[notebooks]` as well. The build produces a
source distribution and a platform-independent Python wheel. Inspect the
contents of both before upload; legacy modules, notebooks and CSV are
intentionally excluded. Install the generated wheel in a fresh environment
and verify imports:

```bash
python -m pip install dist/twig_ensemble-2.2.0-py3-none-any.whl
python -c "import twig_ensemble; print(twig_ensemble.__version__)"
```

## Package identity

The proposed public distribution name is `twig-ensemble`, and its import name
is `twig_ensemble`. Confirm that the distribution name is available to your
account on both PyPI and TestPyPI before uploading. If another publisher owns
it, choose a different distribution name in `pyproject.toml` and update the
metadata lookup in `src/twig_ensemble/__init__.py` and packaging tests; the
Python import name can stay unchanged.

The version starts at `2.2.0` to reflect the existing model version. Change
the version in `pyproject.toml` for later releases; do not reuse a published
version. Check repository URLs and confirm the license/copyright decision.
No publisher identity or email address has been invented.

## TestPyPI, then PyPI

Create the applicable account and obtain authentication before publishing.
Never commit API tokens; use a securely configured credential or trusted
publishing. Build into a clean `dist/` directory so old artifacts are not
uploaded accidentally.

Optional test release:

```bash
python -m twine upload --repository testpypi dist/*
```

To test installation from TestPyPI, first install dependencies from normal PyPI
in a disposable environment, then install only your candidate distribution:

```bash
python -m pip install numpy pandas scipy scikit-learn joblib
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps twig-ensemble==2.2.0
python -c "import twig_ensemble; print(twig_ensemble.__version__)"
```

After confirming the package name, contents, license and tests:

```bash
python -m twine upload dist/*
```

The included GitHub Actions workflow runs tests and builds/checks packages;
it does not publish automatically. When you are ready, configure PyPI trusted
publishing and add a dedicated release workflow with appropriate protections,
rather than storing a long-lived API token in source. No files have been
uploaded to any package index or remote Git repository.
