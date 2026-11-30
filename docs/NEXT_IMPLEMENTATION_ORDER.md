# Next implementation order

1. Write manifest dataset with explicit task mode and protected-split guard.
2. Write output schema and prediction alignment tests.
3. Write full-state checkpoint and resume utilities, including RNG, AMP scaler, and early stopping.
4. Write validation-only training runner.
5. Add one baseline model adapter and run smoke tests.
6. Add modern model adapters only after official-code and weight audit.
7. Build Direct, Stage 1, and Stage 2 Seed 42 pilot commands.
