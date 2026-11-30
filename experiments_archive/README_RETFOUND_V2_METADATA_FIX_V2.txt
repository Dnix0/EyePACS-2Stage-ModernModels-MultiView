RETFound V2 prediction metadata fix V2

The V2 model training completed successfully. The earlier post-processing script failed only because the manifest CSV did not contain a pre-existing manifest_row column.

This script:
- derives manifest_row from the zero-based row index when absent,
- derives image_name from image_path when absent,
- aligns predictions to the manifest by normalized image_path,
- preserves the trained predictions and official threshold,
- writes a lineage audit JSON,
- does not access Internal or External holdouts.

Run:
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_ENRICH_RETFOUND_V2_PREDICTIONS_METADATA_V2.bat
