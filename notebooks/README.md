# Notebooks

From the repository root, run:

```bash
python -m pip install -e ".[notebooks]"
jupyter lab notebooks
```

Select the Python kernel belonging to the environment you installed into.
Start with the v2.2 experiments or the fraud operations lab. Both are
self-contained and require no external data. The latter generates the
synthetic data on each run; see [data](../data/README.md).

Saved outputs are historical results from the supplied experiments, not a
fresh benchmark of the packaged code. Restart and run all cells to reproduce
or customize the results. Older notebooks are in `archive/`; when rerun
they use the installed implementation, which may differ from the original release.
