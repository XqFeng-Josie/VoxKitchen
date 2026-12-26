"""VoxKitchen ingest sources: how Cuts enter a pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from voxkitchen.ingest.base import IngestConfig, IngestSource
from voxkitchen.ingest.dir_scan import DirScanConfig, DirScanIngestSource
from voxkitchen.ingest.manifest_import import (
    ManifestIngestConfig,
    ManifestIngestSource,
)
from voxkitchen.ingest.recipe_source import RecipeConfig, RecipeIngestSource

if TYPE_CHECKING:
    from voxkitchen.pipeline.spec import IngestSpec

# Registry of ingest sources keyed by the IngestSpec.source literal
_INGEST_SOURCES: dict[str, type[IngestSource]] = {
    "dir": DirScanIngestSource,
    "manifest": ManifestIngestSource,
    "recipe": RecipeIngestSource,
}


def get_ingest_source(name: str) -> type[IngestSource]:
    if name not in _INGEST_SOURCES:
        raise KeyError(
            f"ingest source {name!r} not available in this build. "
            f"Available: {sorted(_INGEST_SOURCES.keys())}"
        )
    return _INGEST_SOURCES[name]


def ingest_config(ingest: IngestSpec) -> IngestConfig:
    """Return the checked arguments of the ``ingest`` block of a pipeline."""
    args = dict(ingest.args)
    if ingest.recipe is not None:
        args.setdefault("recipe", ingest.recipe)
    return get_ingest_source(ingest.source).config_cls.model_validate(args)


__all__ = [
    "DirScanConfig",
    "DirScanIngestSource",
    "IngestConfig",
    "IngestSource",
    "ManifestIngestConfig",
    "ManifestIngestSource",
    "RecipeConfig",
    "RecipeIngestSource",
    "get_ingest_source",
    "ingest_config",
]
