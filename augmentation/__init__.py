"""Augmentation module for test case data augmentation."""

from augmentation.augmentor import TestCaseAugmentor, ModuleConfig
from augmentation.variations import (
    LANGUAGE_VARIATIONS,
    SENIORITY_VARIATIONS,
    DOMAIN_VARIATIONS,
    UNIVERSITY_VARIATIONS,
    Variation,
)

__all__ = [
    "TestCaseAugmentor",
    "ModuleConfig",
    "LANGUAGE_VARIATIONS",
    "SENIORITY_VARIATIONS",
    "DOMAIN_VARIATIONS",
    "UNIVERSITY_VARIATIONS",
    "Variation",
]
