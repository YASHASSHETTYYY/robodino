# Reproduction and validation

Run commands from the workspace containing DREAMER.mat. Inputs and outputs stay in this workspace. The completed study is in this directory. Preserve its sealed files when exploring new recipes.

The completed workflow used joint_data.py, joint_train.py, joint_predict.py and joint_analyze.py in that order. Source snapshots are in sources/. Training completed for all registered runs before prediction. The optional follow-up scripts were joint_gate.py, joint_references.py and joint_explain.py. Supplementary work followed primary test inspection and is disclosed in MANUSCRIPT.md.

To verify the completed study without retraining, run

```powershell
.\.venv\Scripts\python.exe joint_validate.py
```

To run the software tests with a noninteractive plotting backend, run

```powershell
$env:MPLBACKEND = 'Agg'
.\.venv\Scripts\python.exe -m unittest discover -v
```

To regenerate the analysis and figures from sealed predictions, run

```powershell
.\.venv\Scripts\python.exe joint_analyze.py
.\.venv\Scripts\python.exe joint_figures.py
```

These commands regenerate reporting files, so the final package manifest will then require a fresh integrity check. Generation of data from scratch uses joint_data.py. That script checks for an existing sealed cache before writing. A new experimental recipe should use a separately named result directory and document its changes.

The scripts are local CPU workflows and do not require a GPU. Three training worker processes were used, with one PyTorch thread per worker. The exact installed environment is recorded in environment.txt. The machine had Python 3.13.5 and CPU PyTorch 2.15.0. Tests initially encountered a Windows Tk plotting-backend shutdown error. The final successful suite used Agg and completed 45 tests. The final tests.log records that run.

The new trial transformer consumes ten six-second spectral feature vectors, rather than the original raw-waveform ViT patches. Test-person resting baseline features are used without labels. EEGNet uses raw filtered EEG and trial probability averaging. These representation and compute differences must accompany claims about comparisons.

No external cohort, leave-film-out study or measured real-artifact dataset was evaluated. The bibliography review is selective. The completed evidence cannot support a SOTA declaration.
