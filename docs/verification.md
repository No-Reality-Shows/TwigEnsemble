# Packaging verification

This packaging pass was verified on Linux / Python 3.12.16 with NumPy 2.3.5,
pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and Numba 0.68.1.

- Core implementation compared byte-for-byte against the supplied v2.2 engine.
- Editable installation passed; 19 tests passed with NumPy alone, and two
  optional Numba tests were skipped before installing that dependency.
- Both a source distribution and a pure-Python wheel were built. Both passed
  `python -m twine check dist/*`.
- The wheel was installed in a separate virtual environment and its public
  import was verified to resolve to the installed wheel, not the source tree.
- The complete suite passed against the installed wheel: **21 passed**,
  including both Numba parity tests and new package/serialization tests.
- The quick-start script ran successfully.
- All four notebook files passed notebook schema and Python cell syntax
  validation. All code cells in both current notebooks ran successfully
  against the installed package using a headless plotting backend.
  Their existing displayed results remain historical (not regenerated).
- Distribution contents were inspected: no legacy source, notebooks,
  synthetic data, Git metadata, or build cache in the wheel or source archive.
  The source archive includes tests.
- One third-party pytest plugin emitted a deprecation warning. No tests failed.

Only the Python version and platform above were tested locally. GitHub Actions
is configured for other Python versions but has not run on the remote. CUDA
was not tested. These checks do not establish production model suitability.
