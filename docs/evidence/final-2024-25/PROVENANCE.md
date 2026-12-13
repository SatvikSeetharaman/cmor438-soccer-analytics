# Provenance of the approved final run

- **Executed:** December 13, 2026 at 3:50 a.m. CST. The report records the
  retrieval timestamp in UTC.
- **Protocol and code:** [commit c42543d73b9be6449a9284774facf5bba98491be](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/commit/c42543d73b9be6449a9284774facf5bba98491be)
  on project/final-rubric-build. The owner approved a single execution of the
  [exact frozen protocol at that commit](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/blob/c42543d73b9be6449a9284774facf5bba98491be/docs/FINAL_TEST_PROTOCOL.md).
  The current protocol page links back to that approved version.
- **Final input:** One complete 2024–25 season with 380 fixtures and 20 clubs,
  retrieved from the pinned [openfootball source file](https://raw.githubusercontent.com/openfootball/football.json/e6744429ee395bc86f247348c6184bb08d4eb361/2024-25/en.1.json).
  SHA-256 is `c3d18f552d83382cd4b6b21127adbbfe38e7f8618ddc979fb5404f2df07d0a75`.
  The source uses the [upstream public-domain dedication](https://github.com/openfootball/football.json/blob/e6744429ee395bc86f247348c6184bb08d4eb361/LICENSE.md).
- **Verification:** The runner checked the frozen revision, six development
  hashes, split, scaler and estimators before retrieval.
  The [JSON report](report.json) records config, lockfile, protocol and
  implementation hashes, feature and class orders, parameters, library
  versions, scores, calibration, subgroups and uncertainty.

The recorded command used the locked environment:

```sh
uv run --locked python scripts/evaluate_final_football.py --confirm-final-test 2024-25
```

The [generated summary](SUMMARY.md), [JSON report](report.json),
[reliability plot](reliability.png), and [residual plot](residuals.png)
preserve the outputs of that command, with standard Git line endings for text.
Development reproduction uses
the separate downloader and experiment runner in the [README](../../../README.md).
The original development archive and model files remain outside Git.
