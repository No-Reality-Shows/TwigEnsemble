# Historical source (not installed)

- `repo_v1/`: source files and README from the existing Git repository,
  including the original WOE/IV helper, which the original classifier imports.
- `v2_input/`: alternate legacy snapshots from the v2.2 input archive;
  the regressor differs substantially from the repository version.

An obsolete machine-specific commented working-directory line was removed from
the four historical model files; no executable legacy code was changed.
These files are archival and have not been compatibility-tested. Use an older
Git revision and its original dependencies when restoring a legacy model.
Neither these files nor their dependencies are part of the installed distribution.
