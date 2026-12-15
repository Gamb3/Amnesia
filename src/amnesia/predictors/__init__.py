"""Predictors: the protocol, HTTP adapters, parsers and fake models for testing."""

from amnesia.predictors.base import BoundPredictor, Prediction, Predictor, bind
from amnesia.predictors.fakes import FakeDistractedModel, FakeHonestModel, FakeLeakyModel
from amnesia.predictors.ollama import Ollama
from amnesia.predictors.openai_compat import OpenAICompatible
from amnesia.predictors.parsers import LabelParser, NumberParser, RegexParser, get_parser

__all__ = [
    "BoundPredictor",
    "FakeDistractedModel",
    "FakeHonestModel",
    "FakeLeakyModel",
    "LabelParser",
    "NumberParser",
    "Ollama",
    "OpenAICompatible",
    "Prediction",
    "Predictor",
    "RegexParser",
    "bind",
    "get_parser",
]
