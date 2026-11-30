# Validation-only Trainer Protocol V1

- Loss: standard BCEWithLogitsLoss for Direct, Stage 1, and Stage 2.
- No automatic class weighting or focal loss.
- Stage 2 is filtered to Grade 1-4 and is positive-majority; legacy positive weights must not be inherited.
- Checkpoint selection: maximum validation F1.
- Threshold: selected only on validation using a fixed 0.01-0.99 grid. Tie-break is closest to 0.50, then lower threshold.
- Protected splits are never loaded by the training runner.
- Each best checkpoint writes a validation NPZ with alignment metadata.
- `last.pth` and `best_f1.pth` use the same full-state schema.
- Resume restores model, optimizer, scheduler, AMP scaler, early stopping, history, and all RNG states.
