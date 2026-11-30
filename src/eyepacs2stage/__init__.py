"""Core package for the locked EyePACS 2-stage study.

Submodules are intentionally not imported eagerly so manifest auditing can run
on lightweight systems that do not have the GPU/PyTorch environment installed.
"""

__all__ = ["manifest", "dataset", "checkpointing", "predictions"]
