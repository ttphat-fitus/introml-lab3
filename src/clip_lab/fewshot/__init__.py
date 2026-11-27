"""Public method and input contracts for the Week 2 few-shot handoff."""

from .contracts import FeatureBundle, FeaturePartition, TextClassifier, load_feature_bundle, save_feature_bundle
from .sampling import ShotSample, sample_k_shot

__all__ = ["FeatureBundle", "FeaturePartition", "TextClassifier", "ShotSample", "sample_k_shot",
           "load_feature_bundle", "save_feature_bundle"]
