"""YAML config for the CLI. API keys are read from environment variables, never from here."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from amnesia.cost import Pricing
from amnesia.probes import REGISTRY, Probe


class PredictorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["openai_compatible", "ollama", "python"]
    # openai_compatible / ollama
    model: str | None = None
    base_url: str | None = None
    host: str = "http://localhost:11434"
    api_key_env: str | None = "OPENAI_API_KEY"
    prompt: str | None = None
    prompt_file: str | None = None
    system: str | None = None
    parser: str = "number"
    max_tokens: int = 16
    temperature: float = 0.0
    num_ctx: int | None = 2048  # ollama only: a small context keeps the model on the GPU
    # python
    callable: str | None = Field(default=None, description="'package.module:function'")
    cache_id: str | None = None

    @model_validator(mode="after")
    def _check(self) -> PredictorConfig:
        if self.kind == "python":
            if not self.callable or ":" not in self.callable:
                raise ValueError("python predictor needs callable: 'package.module:function'")
        else:
            if not self.model:
                raise ValueError(f"{self.kind} predictor needs model")
            if not (self.prompt or self.prompt_file):
                raise ValueError(f"{self.kind} predictor needs prompt or prompt_file")
            if self.kind == "openai_compatible" and not self.base_url:
                raise ValueError("openai_compatible predictor needs base_url")
        return self


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_repeats: int = 1
    concurrency: int = 8
    rate_limit_per_s: float | None = None
    seed: int = 0
    n_boot: int = 2000
    cache: str | None = ".amnesia/cache.sqlite"


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    markdown: str | None = "audit.md"
    json_path: str | None = Field(default="audit.json", alias="json")


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    data: str
    model_cutoff: str | list[str] | None = None
    metric: Literal["ic", "hit_rate"] = "ic"
    predictor: PredictorConfig
    pricing: Pricing | None = None
    probes: list[str] = Field(default_factory=lambda: ["cutoff_decay", "mask"])
    run: RunConfig = Field(default_factory=RunConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _check_probes(self) -> AuditConfig:
        unknown = [p for p in self.probes if p not in REGISTRY]
        if unknown:
            raise ValueError(f"unknown probe(s) {unknown}; choose from {sorted(REGISTRY)}")
        return self

    # paths inside the config are relative to the config file
    _base: Path = Path(".")

    def resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self._base / p

    def cutoff(self) -> Any:
        if isinstance(self.model_cutoff, list):
            return tuple(self.model_cutoff)
        return self.model_cutoff

    def build_probes(self) -> list[Probe]:
        return [REGISTRY[name]() for name in self.probes]

    def build_predictor(self) -> object:
        pc = self.predictor
        if pc.kind == "python":
            assert pc.callable is not None
            mod_name, _, attr = pc.callable.partition(":")
            obj = importlib.import_module(mod_name)
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj
        prompt = pc.prompt
        if pc.prompt_file:
            prompt = self.resolve(pc.prompt_file).read_text(encoding="utf-8")
        assert prompt is not None
        assert pc.model is not None
        if pc.kind == "ollama":
            from amnesia.predictors import Ollama

            return Ollama(
                pc.model,
                prompt,
                pc.parser,
                host=pc.host,
                max_tokens=pc.max_tokens,
                temperature=pc.temperature,
                num_ctx=pc.num_ctx,
            )
        from amnesia.predictors import OpenAICompatible

        assert pc.base_url is not None
        return OpenAICompatible(
            pc.base_url,
            pc.model,
            prompt,
            pc.parser,
            system=pc.system,
            api_key_env=pc.api_key_env,
            max_tokens=pc.max_tokens,
            temperature=pc.temperature,
        )


def load_config(path: str | Path) -> AuditConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    cfg = AuditConfig.model_validate(raw)
    cfg._base = path.parent
    return cfg
