Place these files in the project root and run the BAT.
Required prediction paths are the three official MaxViT output folders for seeds 42, 1234, and 2025.
The script aligns 7,026 Validation images, computes arithmetic mean probability, selects one exact-F1 threshold on Validation only, and reports image, grade, patient, unilateral/bilateral, calibration, and seed-correlation results.
Internal and External are not accessed.
Upload the output JSON and mean-probability CSV after completion.
