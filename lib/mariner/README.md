# marin-mariner

MARINER's mixture-selection package. The repository's [root README](../../README.md) covers installation, the
`mariner` commands, and the reproductions of the paper's mixtures, figures and main table.

## Tests

From the repository root:

```bash
uv run --package marin-mariner --extra olmix --extra figures --group test pytest lib/mariner/tests
uv run --package marin-mariner --extra olmix --extra figures --group test pytest lib/mariner/tests \
  -m data_integration -n auto --mariner-data DIR --session-timeout=3600
```

The first command runs the tests that need no dataset. The second runs the `data_integration` tests against a
mariner-data snapshot in `DIR` (`mariner download --out DIR`). They refit the three swarms and the Olmix laws and
compare them with the released tables, and they draw all 31 figures from their documented inputs, checking each
against a number or claim in the paper. The [figure index and notes](../../README.md#reproducing-the-figures) give
the two corrections to the snapshot's input index and the proportional-repeat band widths. The tests of the full
Olmix proposal refits run on macOS arm64 with numpy and scipy on Accelerate, where the released laws were fitted,
and skip elsewhere. There the suite takes about 10 minutes, most of it the OlmoBaseEval Easy Olmix refit.

The committed PDFs in [`paper_figures/`](paper_figures/) use mariner-data revision `1ee93985216e` and were drawn on macOS arm64
with the lockfile's versions.
PDF bytes depend on the platform and the BLAS build, so the tests do not compare them with the committed files.
