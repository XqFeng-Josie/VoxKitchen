"""Recipe base class: parse (and optionally download) a dataset into a CutSet."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import soundfile as sf

from voxkitchen.schema.cut import Cut
from voxkitchen.schema.cutset import CutSet
from voxkitchen.schema.provenance import Provenance
from voxkitchen.schema.supervision import Supervision
from voxkitchen.utils.audio import recording_from_file
from voxkitchen.utils.time import now_utc

if TYPE_CHECKING:
    from voxkitchen.pipeline.context import RunContext

logger = logging.getLogger(__name__)

Gender = Literal["m", "f", "o"]

_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar.bz2")


class Recipe(ABC):
    name: str = ""

    # Override in subclasses that support download.
    # Mapping of subset name → list of URLs to download.
    download_urls: dict[str, list[str]] = {}

    # Compressed download size per subset, in bytes. Keys mirror
    # ``download_urls``. Values are pulled from HEAD-probed
    # Content-Length on the canonical mirror. Empty when sizes aren't
    # statically known (e.g. recipes that fetch from HuggingFace at
    # runtime, or manual-download recipes).
    download_sizes: dict[str, int] = {}

    @abstractmethod
    def prepare(self, root: Path, subsets: list[str] | None, ctx: RunContext) -> CutSet:
        """Parse a locally-present dataset and return a CutSet."""

    @property
    def can_download(self) -> bool:
        """False for corpora that the user has to download by hand."""
        return bool(self.download_urls) or type(self).download is not Recipe.download

    def download(self, root: Path, subsets: list[str] | None) -> None:
        """Download dataset files to *root*.

        The default implementation downloads from ``download_urls`` (if
        defined) and extracts tar archives.  Subclasses may override for
        custom download logic (e.g. HuggingFace ``datasets`` library).
        """
        if not self.download_urls:
            raise NotImplementedError(
                f"recipe {self.name!r} does not support automatic download. "
                f"Please download the dataset manually and provide the root path."
            )
        from voxkitchen.utils.download import format_bytes

        target_subsets = subsets or list(self.download_urls)
        for subset in target_subsets:
            if subset not in self.download_urls:
                raise ValueError(
                    f"unknown subset {subset!r} for {self.name}. "
                    f"Available: {list(self.download_urls)}"
                )
        # Print the total volume the user is about to fetch BEFORE any
        # network call. For multi-GB datasets this is the difference
        # between "I started a 50 GB download and didn't know" and
        # "I started a 50 GB download knowing the cost". One log line
        # per recipe-invocation, not per URL.
        total = sum(self.download_sizes.get(s, 0) for s in target_subsets)
        if total > 0:
            logger.info(
                "recipe %s: about to download %s across %d subset(s) — %s",
                self.name,
                format_bytes(total),
                len(target_subsets),
                ", ".join(target_subsets),
            )

        for subset in target_subsets:
            urls = self.download_urls[subset]
            size = self.download_sizes.get(subset)
            if size:
                logger.info(
                    "recipe %s subset %r: downloading %s",
                    self.name,
                    subset,
                    format_bytes(size),
                )
            for url in urls:
                self._fetch(url, root, subset, size=size if len(urls) == 1 else None)

    def _fetch(self, url: str, root: Path, subset: str, *, size: int | None = None) -> None:
        """Download one file to *root* and unpack it there if it is an archive."""
        from voxkitchen.utils.download import download_file

        path = root / url.rsplit("/", 1)[-1]
        if size and path.is_file() and 0 < path.stat().st_size < size:
            # download_file() takes any non-empty file for a finished download.
            # Its own partial files have another name, so this one is the user's.
            raise OSError(
                f"{path} is incomplete: it has {path.stat().st_size} of {size} bytes. Resume the "
                f"download with the tool you used for it (e.g. wget -c {url}), or delete the file, "
                "then run this again."
            )
        download_file(url, path, desc=f"{self.name}/{subset}")
        if path.name.endswith(_ARCHIVE_SUFFIXES):
            with self._unpacking(root, subset):
                self._unpack(path, root)

    def _unpack(self, archive: Path, root: Path) -> None:
        """Extract *archive* into *root*. Override for archives inside archives."""
        from voxkitchen.utils.download import extract_tar

        extract_tar(archive, root)

    @contextmanager
    def _unpacking(self, root: Path, subset: str) -> Iterator[None]:
        """Leave a marker file behind if the enclosed work does not finish.

        A half-unpacked corpus looks like a small complete one, so
        ``_corpus_dir()`` refuses to read a directory with such a marker.
        """
        marker = root / f".{self.name}.{subset}.unpacking"
        marker.touch()
        yield
        marker.unlink()

    def _corpus_dir(self, root: Path, *names: str, subsets: list[str] | None = None) -> Path:
        """Return ``root/<name>`` for the first name that exists, else *root*.

        Archives unpack into a directory of their own; users pass either its
        parent or that directory. Raises if a download into it was interrupted
        while unpacking. Pass *subsets* when they are named like the downloads,
        to ignore an interrupted download of another subset.
        """
        if not root.is_dir():
            raise FileNotFoundError(f"{self.name}: dataset directory not found: {root}")
        for folder in (root, root.parent):
            for marker in sorted(folder.glob(f".{self.name}.*.unpacking")):
                subset = marker.name[len(self.name) + 2 : -len(".unpacking")]
                if subsets is None or subset in subsets:
                    raise FileNotFoundError(
                        f"{self.name}: unpacking {subset!r} into {folder} did not finish, so the "
                        f"data is incomplete. Run the download again (or delete {marker} if you "
                        "completed it by hand)."
                    )
        return next((root / n for n in names if (root / n).is_dir()), root)

    def _pick_subsets(
        self,
        requested: list[str] | None,
        *,
        found: Collection[str],
        where: Path,
        known: Sequence[str] = (),
    ) -> list[str]:
        """Return the subsets to parse, each once.

        Without a request that is everything *found* on disk. A subset asked for
        by name must be there: leaving it out would pass a typo or a partial
        download off as the complete selection.
        """
        if not requested:
            if not found:
                expected = f" (expected one of {list(known)})" if known else ""
                raise FileNotFoundError(f"{self.name}: no subset found under {where}{expected}")
            return list(found)
        for subset in requested:
            if known and subset not in known:
                raise ValueError(
                    f"unknown subset {subset!r} for {self.name}. Available: {list(known)}"
                )
            if subset not in found:
                raise FileNotFoundError(
                    f"{self.name}: subset {subset!r} not found under {where}. "
                    f"Present: {list(found) or 'none'}"
                )
        return list(dict.fromkeys(requested))


class CutCollector:
    """Builds the cuts of one ``prepare()`` call and reports what it left out.

    One cut per audio file, covering the whole file. Utterances that cannot be
    used are counted per reason and logged once by ``finish()``.
    """

    def __init__(self, recipe: str, ctx: RunContext) -> None:
        self._recipe = recipe
        self._ctx = ctx
        self._cuts: list[Cut] = []
        self._paths: dict[str, Path] = {}
        self._skipped: Counter[str] = Counter()
        self._examples: dict[str, str] = {}

    def skip(self, reason: str, example: str | Path) -> None:
        """Count something that will be missing from the CutSet."""
        self._skipped[reason] += 1
        self._examples.setdefault(reason, str(example))

    def add(
        self,
        cut_id: str,
        audio_path: Path,
        *,
        text: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        gender: Gender | None = None,
        age_range: str | None = None,
        label: str = "text",
        custom: dict[str, Any] | None = None,
    ) -> None:
        """Add the cut for one audio file.

        *cut_id* also becomes the recording id. Without *text* or *speaker* the
        cut gets no supervision; *label* is the suffix of the supervision id.
        """
        if cut_id in self._paths:
            if self._paths[cut_id] != audio_path:
                raise ValueError(
                    f"{self._recipe}: two files want the cut id {cut_id!r}: "
                    f"{self._paths[cut_id]} and {audio_path}"
                )
            self.skip("listed more than once", audio_path)
            return
        if not audio_path.is_file():
            self.skip("audio file missing", audio_path)
            return
        try:
            rec = recording_from_file(audio_path, recording_id=cut_id)
        except (sf.SoundFileError, OSError) as exc:
            # One corrupt file must not abort the ingest of a large corpus.
            self.skip("audio file unreadable", f"{audio_path} ({exc})")
            return
        if rec.num_samples == 0:
            self.skip("audio file empty", audio_path)
            return

        supervisions = []
        if text is not None or speaker is not None:
            supervisions.append(
                Supervision(
                    id=f"{cut_id}__{label}",
                    recording_id=rec.id,
                    start=0.0,
                    duration=rec.duration,
                    text=text,
                    speaker=speaker,
                    language=language,
                    gender=gender,
                    age_range=age_range,
                )
            )
        self._paths[cut_id] = audio_path
        self._cuts.append(
            Cut(
                id=cut_id,
                recording_id=rec.id,
                start=0.0,
                duration=rec.duration,
                recording=rec,
                supervisions=supervisions,
                provenance=Provenance(
                    source_cut_id=None,
                    generated_by=f"{self._recipe}_recipe@1",
                    stage_name=self._ctx.stage_name,
                    created_at=now_utc(),
                    pipeline_run_id=self._ctx.pipeline_run_id,
                ),
                custom=custom or {},
            )
        )

    def finish(self, where: Path) -> CutSet:
        """Log what was skipped and return the CutSet; raise if it is empty."""
        reasons = [
            f"{reason}: {count}, e.g. {self._examples[reason]}"
            for reason, count in self._skipped.items()
        ]
        if not self._cuts:
            raise FileNotFoundError(
                f"{self._recipe}: no usable utterance under {where}. "
                + ("; ".join(reasons) or "Is this the right directory?")
            )
        for reason in reasons:
            logger.warning("%s: skipped entries, %s", self._recipe, reason)
        return CutSet(self._cuts)


def find_files(directory: Path, pattern: str) -> list[Path]:
    """Return the files below *directory* that match *pattern*, sorted.

    Leaves out the ``._*`` companions that macOS adds to archives: LibriTTS-R
    ships some, and they are not audio despite their ``.wav`` suffix.
    """
    return sorted(p for p in directory.rglob(pattern) if not p.name.startswith("._"))
