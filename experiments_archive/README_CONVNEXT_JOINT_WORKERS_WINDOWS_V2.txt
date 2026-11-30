This V2 fixes the invalid V1 Windows worker test.
Cause of V1 failure: FundusDataset was loaded through a dynamic module name, so Windows spawn workers could not pickle/import the class.
V2 imports the Joint runner normally, uses multiprocessing.freeze_support(), and repeats each B4/B8/B12 x W0/W2/W4/W8 loader test three times.
Run RUN_CONVNEXT_JOINT_WORKERS_WINDOWS_V2.bat and upload worker_audit_v2.json plus worker_benchmark_summary.csv.
