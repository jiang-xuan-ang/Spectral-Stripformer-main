# v1.0.0 release and DOI procedure

This repository is prepared for the first archival release. Before submission, create a GitHub Release with tag `v1.0.0` and archive it through a GitHub--Zenodo integration.

1. Enable the repository in the Zenodo GitHub integration while signed in to the account that can create records.
2. Push this prepared repository and create the `v1.0.0` GitHub Release. Do not alter release files after the archive record is created.
3. Confirm that Zenodo generates a public record with a version DOI and a concept DOI, and that the record lists the MIT licence, both authors, and the included checkpoint.
4. Add the issued version DOI to `CITATION.cff`, the GitHub Release description, and the manuscript Data Availability statement. Cite the archived software record in the manuscript reference list.
5. Download the archived bundle outside the author account, verify the checkpoint SHA256, and test the evaluation command before submission.

GitHub alone is not a persistent DOI archive. The submission-ready identifier is the DOI minted by the archive record, not a GitHub branch URL.
