# RoboDINO-Bio in-depth research paper

The report is available as [Markdown](RoboDINO_Bio_In_Depth_Paper.md) and a [formatted PDF](RoboDINO_Bio_In_Depth_Paper.pdf).

It covers the completed joint_dreamer_v1 experiment, verified literature, architecture and objectives, data processing, controls, calibration, CMRS, class-wise results, explanation limits and research limitations. Supplementary EEGNet/GP comparisons and post-primary quality-gated fusion remain labeled as supplementary or exploratory.

The underlying experiment is preserved. This report adds no new model training or empirical superiority claim. The main findings remain weak discrimination and an inconclusive primary robustness comparison. The review is selective, and the manuscript requires author information and scientific review before submission.

The PDF uses a readable single-column layout with numbered tables, figures and equations, linked references and navigation bookmarks. The visual contact sheet and selected page previews are included for layout review. The source-evidence file records hashes for the frozen result inputs.

From the workspace root, run the following commands to reproduce and check the documents.

```powershell
.\.venv\Scripts\python.exe build_in_depth_paper.py
.\.venv\Scripts\python.exe validate_in_depth_paper.py
```

Rendering requires the original analysis dependencies plus ReportLab, pypdf and PyMuPDF. Their installed versions are recorded in rendering_environment.txt. The document build and validation are separate from the original model training environment.

The document_validation.json file records numbering, PDF text and page-boundary checks, input identity verification and 340 appendix numeric-cell comparisons. The 45 model tests cited in the paper are the saved completed-study tests. They were not rerun as part of this document-only task.
