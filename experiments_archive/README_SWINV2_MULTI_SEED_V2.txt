V2 fixes the V1 builder error by supporting typed SEED assignments, config dictionaries, and keyword-style seed declarations.

Run order:
1. RUN_BUILD_SWINV2_MULTI_SEED_V2.bat
2. RUN_SWINV2_BASE_S1234_B16W2_V2.bat
3. After completion, RUN_SWINV2_BASE_S2025_B16W2_V2.bat

If the builder still cannot locate the declaration, upload SWINV2_SEED_DECLARATION_DIAGNOSTIC.txt. Do not modify the official Seed42 runner manually.
