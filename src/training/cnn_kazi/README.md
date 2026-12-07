# CNN Training — Kazi

This directory contains Kazi's CNN training, resume, and experiment entry
points. Run them from the repository root:

```powershell
python -m src.training.cnn_kazi.train_cnn
python -m src.training.cnn_kazi.train_cnn_5000
python -m src.training.cnn_kazi.train_cnn_5000_lab_l
python -m src.training.cnn_kazi.resume_cnn_5000_lab_l
```

Checkpoints remain under `checkpoints/`; plots and predictions remain under
`results/`, organized by experiment. These generated artifacts are local-only
and excluded from Git.
