"""Shared fixtures for recipe unit tests.

Each fixture copies the directory layout, file names and metadata columns of the
real corpus, as found in the published archive or its documentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def write_audio(path: Path, *, frequency: float = 440.0) -> None:
    """Write 0.1 s of tone in the format the file name asks for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(1600, dtype=np.float32) / 16000
    sf.write(path, 0.3 * np.sin(2 * np.pi * frequency * t), 16000)


@pytest.fixture
def mock_librispeech(tmp_path: Path) -> Path:
    """Create a tiny LibriSpeech-like directory with 2 utterances."""
    subset = tmp_path / "train-clean-100" / "1089" / "134686"
    subset.mkdir(parents=True)
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5
    for utt_id in ["0001", "0002"]:
        sf.write(subset / f"1089-134686-{utt_id}.flac", audio, 16000)
    (subset / "1089-134686.trans.txt").write_text(
        "1089-134686-0001 HELLO WORLD\n1089-134686-0002 GOODBYE WORLD\n"
    )
    return tmp_path


@pytest.fixture
def mock_commonvoice(tmp_path: Path) -> Path:
    """Create a language directory with the files of a Common Voice 17+ release.

    train/dev/test are drawn from validated.tsv; validated, invalidated and other
    are disjoint. The last four TSV files do not list clips. The files are written
    without quoting, so quotation marks in sentences are plain characters.
    """
    root = tmp_path / "cv-corpus-17.0-2024-03-15" / "en"
    columns = (
        "client_id path sentence_id sentence sentence_domain up_votes down_votes "
        "age gender accents variant locale segment"
    ).split()
    train = ["spk1", "cv_en_1.mp3", "s1", '"Stop', "", "3", "0", "twenties", "male_masculine"]
    train += ["United States English", "", "en", ""]
    dev = ["spk2", "cv_en_2.mp3", "s2", "go on", "", "2", "1", "", "female_feminine"]
    dev += ["", "", "en", ""]
    test = ["spk3", "cv_en_3.mp3", "s3", 'he said "no"', "", "2", "0", "", "", "", "", "en", ""]
    unsplit = ["spk1", "cv_en_4.mp3", "s4", "wait", "", "2", "0", "", "", "", "", "en", ""]
    rejected = ["spk4", "cv_en_5.mp3", "s5", "not said", "", "0", "2", "", "", "", "", "en", ""]
    unreviewed = ["spk5", "cv_en_6.mp3", "s6", "maybe", "", "1", "0", "", "", "", "", "en", ""]
    for name, rows in {
        "train": [train],
        "dev": [dev],
        "test": [test],
        "validated": [train, dev, test, unsplit],
        "invalidated": [rejected],
        "other": [unreviewed],
    }.items():
        for row in rows:
            write_audio(root / "clips" / row[1])
        lines = ["\t".join(cells) for cells in (columns, *rows)]
        (root / f"{name}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, header in {
        "clip_durations": "clip\tduration[ms]",
        "reported": "sentence_id\tsentence\tlocale\treason",
        "validated_sentences": "sentence_id\tsentence\tsentence_domain\tsource\tis_used",
        "unvalidated_sentences": "sentence_id\tsentence\tsentence_domain\tsource",
    }.items():
        (root / f"{name}.tsv").write_text(f"{header}\nx\ty\tz\tw\tv\n", encoding="utf-8")
    return root


@pytest.fixture
def mock_aishell(tmp_path: Path) -> Path:
    """Create an extracted AISHELL-1 tree with one speaker in two of the subsets."""
    corpus = tmp_path / "data_aishell"
    for subset, speaker, number in [
        ("train", "S0002", "0122"),
        ("train", "S0002", "0123"),
        ("dev", "S0724", "0121"),
    ]:
        write_audio(corpus / "wav" / subset / speaker / f"BAC009{speaker}W{number}.wav")
    (corpus / "transcript").mkdir()
    (corpus / "transcript" / "aishell_transcript_v0.8.txt").write_text(
        "BAC009S0002W0122 而 对 楼市 成交\n"
        "BAC009S0002W0123 也 成为 地方 政府\n"
        "BAC009S0724W0121 广州市 房地产 中介\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def mock_ljspeech(tmp_path: Path) -> Path:
    """Create a tiny LJSpeech-1.1-like directory with 2 utterances.

    Mirrors the real layout: a single ``metadata.csv`` (pipe-separated, no
    header, three columns per row) plus a flat ``wavs/`` directory.
    """
    ls_root = tmp_path / "LJSpeech-1.1"
    wavs = ls_root / "wavs"
    wavs.mkdir(parents=True)
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5
    for utt in ["LJ001-0001", "LJ001-0002"]:
        sf.write(wavs / f"{utt}.wav", audio, 16000)
    # Row 1 has identical raw/normalized; row 2 differs (normalization
    # expanded "Mr." to "Mister") so the recipe's preference for the
    # normalized column shows up in tests.
    (ls_root / "metadata.csv").write_text(
        "LJ001-0001|Hello world.|Hello world.\nLJ001-0002|Hi Mr. Smith.|Hi Mister Smith.\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def mock_aishell3(tmp_path: Path) -> Path:
    """Create the tree that data_aishell3.tgz extracts to: flat, no top directory.

    Two speakers, three utterances total. ``content.txt`` uses the
    interleaved character + pinyin format of the real corpus, and
    ``spk-info.txt`` carries gender for one of the two speakers (the
    other is intentionally missing so we can verify graceful fallback).
    """
    ds_root = tmp_path

    # spk-info.txt — tab-separated speaker metadata
    (ds_root / "spk-info.txt").write_text(
        "# voice-file name; age group; gender; accent\n\n"
        "SSB0005\tB\tmale\tnorth\nSSB0009\tC\tfemale \tsouth\n",
        encoding="utf-8",
    )

    # train subset — two speakers, three utterances total
    train_dir = ds_root / "train"
    wav_root = train_dir / "wav"
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5
    for spk, utt in [("SSB0005", "0001"), ("SSB0005", "0002"), ("SSB0009", "0001")]:
        spk_dir = wav_root / spk
        spk_dir.mkdir(parents=True, exist_ok=True)
        sf.write(spk_dir / f"{spk}{utt}.wav", audio, 16000)

    (train_dir / "content.txt").write_text(
        "SSB00050001.wav\t你 ni3 好 hao3 世 shi4 界 jie4\n"
        "SSB00050002.wav\t再 zai4 见 jian4\n"
        "SSB00090001.wav\t早 zao3 上 shang4 好 hao3\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture
def mock_libritts(tmp_path: Path) -> Path:
    """Create a tiny LibriTTS-like directory under <tmp>/LibriTTS/.

    Two speakers, two utterances in train-clean-100. One utterance has
    both a normalized and an original transcript (normalized must win);
    the other has only the original (so we exercise the fallback path).
    The optional speakers.tsv is included to verify gender enrichment
    when the file is present.
    """
    lt_root = tmp_path / "LibriTTS"
    subset_dir = lt_root / "train-clean-100"
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5

    # Speaker 1089, chapter 134686 — has both normalized and original text
    ch1 = subset_dir / "1089" / "134686"
    ch1.mkdir(parents=True)
    sf.write(ch1 / "1089_134686_000001_000000.wav", audio, 16000)
    (ch1 / "1089_134686_000001_000000.normalized.txt").write_text("Hello, world.", encoding="utf-8")
    (ch1 / "1089_134686_000001_000000.original.txt").write_text("HELLO WORLD", encoding="utf-8")

    # Speaker 2289, chapter 200000 — only original text (no normalized file)
    ch2 = subset_dir / "2289" / "200000"
    ch2.mkdir(parents=True)
    sf.write(ch2 / "2289_200000_000001_000000.wav", audio, 16000)
    (ch2 / "2289_200000_000001_000000.original.txt").write_text("Goodbye world.", encoding="utf-8")

    # Header + two readers (1089 female, 2289 male) to verify gender lookup
    (lt_root / "speakers.tsv").write_text(
        "READER\tGENDER\tSUBSET\tNAME\n"
        "1089\tF\ttrain-clean-100\tFirst Reader\n"
        "2289\tM\ttrain-clean-100\tSecond Reader\n",
        encoding="utf-8",
    )

    return tmp_path


@pytest.fixture
def mock_musan(tmp_path: Path) -> Path:
    """Create a tiny MUSAN-like directory with one file per major category.

    Mirrors the real layout: ``musan/{noise,music,speech}/<subcategory>/*.wav``.
    Two files in `noise/` (different subcategories) so we can verify the
    subcategory tag survives; one each in music and speech to confirm
    other categories produce cuts too.
    """
    ds = tmp_path / "musan"
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5
    fixtures = [
        ("noise", "free-sound", "noise-free-sound-0000.wav"),
        ("noise", "sound-bible", "noise-sound-bible-0001.wav"),
        ("music", "fma", "music-fma-0000.wav"),
        ("speech", "librivox", "speech-librivox-0000.wav"),
    ]
    for cat, subcat, name in fixtures:
        d = ds / cat / subcat
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / name, audio, 16000)
    return tmp_path


@pytest.fixture
def mock_cnceleb(tmp_path: Path) -> Path:
    """Create a tiny CN-Celeb-1-like tree under <tmp>/CN-Celeb_flac/.

    Mirrors the layout the real cn-celeb_v2.tar.gz produces — verified
    against the actual ~21 GB tarball:

    - ``data/<spk>/<utt>.flac`` — audio of all speakers, including the
      eval ones (here 4 utterances across 3 speakers).
    - ``dev/dev.lst`` — speaker IDs only (one per line), not paths.
      Here, id00000 is in dev; id00001 is not.
    - ``eval/enroll/<spk>-enroll.flac`` — flat directory of enrolment
      recordings. Speaker id is the dash-prefix of the filename.
    - ``eval/test/<spk>-<utt>.flac`` — flat directory of test trial
      recordings.

    The fixture also creates ``eval/lists/{enroll,test}.lst`` files
    that the recipe does NOT consume (it walks the directories
    directly because .lst lines spell paths with ``.wav`` while the
    on-disk files are ``.flac``). They are present only to mirror
    the real release; tests don't reference them.
    """
    ds_root = tmp_path / "CN-Celeb_flac"
    data_root = ds_root / "data"
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5

    # data/ — the file names repeat across speakers
    for speaker, utts in [
        ("id00000", ["interview-01-001", "vlog-01-001"]),
        ("id00001", ["interview-01-001"]),
        ("id00800", ["singing-01-001"]),
    ]:
        spk_dir = data_root / speaker
        spk_dir.mkdir(parents=True, exist_ok=True)
        for utt in utts:
            sf.write(spk_dir / f"{utt}.flac", audio, 16000, format="FLAC")

    # dev/dev.lst — one speaker id. id00000 is in dev; id00001 is not.
    dev_dir = ds_root / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "dev.lst").write_text("id00000\n", encoding="utf-8")

    # eval/enroll/ and eval/test/ — flat directories with speaker-prefixed
    # filenames. Two enrol files (one per eval speaker) + two test files.
    enroll_dir = ds_root / "eval" / "enroll"
    test_dir = ds_root / "eval" / "test"
    enroll_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sf.write(enroll_dir / "id00800-enroll.flac", audio, 16000, format="FLAC")
    sf.write(enroll_dir / "id00801-enroll.flac", audio, 16000, format="FLAC")
    sf.write(test_dir / "id00800-singing-01-001.flac", audio, 16000, format="FLAC")
    sf.write(test_dir / "id00801-vlog-01-001.flac", audio, 16000, format="FLAC")

    # The real corpus also has eval/lists/*.lst alongside; ship empty
    # placeholders so the directory tree matches reality (the recipe
    # does not read them).
    lists_dir = ds_root / "eval" / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    (lists_dir / "enroll.lst").write_text(
        "id00800-enroll enroll/id00800-enroll.wav\nid00801-enroll enroll/id00801-enroll.wav\n",
        encoding="utf-8",
    )
    (lists_dir / "test.lst").write_text(
        "test/id00800-singing-01-001.wav\ntest/id00801-vlog-01-001.wav\n", encoding="utf-8"
    )

    return tmp_path


@pytest.fixture
def mock_libritts_r(tmp_path: Path) -> Path:
    """Create a tiny LibriTTS-R-like directory under <tmp>/LibriTTS_R/.

    Layout mirrors LibriTTS (same subset names, same per-utterance
    ``.normalized.txt`` / ``.original.txt`` files, same
    ``speakers.tsv``) — the only difference is the top dir name. One
    utterance with both texts, one with only the original, to exercise
    the same fallback paths as the LibriTTS fixture.
    """
    ltr_root = tmp_path / "LibriTTS_R"
    subset_dir = ltr_root / "train-clean-100"
    audio = np.sin(np.linspace(0, 1, 16000)).astype(np.float32) * 0.5

    ch1 = subset_dir / "1089" / "134686"
    ch1.mkdir(parents=True)
    sf.write(ch1 / "1089_134686_000001_000000.wav", audio, 16000)
    (ch1 / "1089_134686_000001_000000.normalized.txt").write_text("Hello, world.", encoding="utf-8")
    (ch1 / "1089_134686_000001_000000.original.txt").write_text("HELLO WORLD", encoding="utf-8")

    ch2 = subset_dir / "2289" / "200000"
    ch2.mkdir(parents=True)
    sf.write(ch2 / "2289_200000_000001_000000.wav", audio, 16000)
    (ch2 / "2289_200000_000001_000000.original.txt").write_text("Goodbye world.", encoding="utf-8")

    (ltr_root / "speakers.tsv").write_text(
        "READER\tGENDER\tSUBSET\tNAME\n"
        "1089\tF\ttrain-clean-100\tFirst Reader\n"
        "2289\tM\ttrain-clean-100\tSecond Reader\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def mock_thorsten_voice(tmp_path: Path) -> Path:
    """Create the tree that thorsten-de_v02.tgz extracts to: ``thorsten-de/``.

    metadata.csv has two columns, id and text. The third row uses the optional
    column with the normalized text.
    """
    corpus = tmp_path / "thorsten-de"
    rows = [
        "7b3580790ba321f4f97a82d24d49695d|In Afghanistan gilt kein generelles Tempolimit.",
        "388be97830d5c101d47435671813bfde|Das ist doch viel witziger.",
        "c471284d09361904a5f75a75fbd67018|Hi Dr. Meier.|Hi Doktor Meier.",
    ]
    for row in rows:
        write_audio(corpus / "wavs" / f"{row.split('|')[0]}.wav")
    (corpus / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (corpus / "metadata_train.csv").write_text(rows[0] + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def mock_thchs30(tmp_path: Path) -> Path:
    """Create the tree that data_thchs30.tgz extracts to.

    data/ holds all audio and transcripts. The split directories hold copies of
    the audio, but their ``.wav.trn`` files contain just the path of the real
    transcript, as text.
    """
    corpus = tmp_path / "data_thchs30"
    transcripts = {
        ("train", "A11_0"): "绿 是 阳春 烟 景\nlv4 shi4 yang2 chun1 yan1 jing3\nl v4 sh ix4\n",
        ("train", "A11_1"): "再 见\n",  # no pinyin and phoneme lines
        ("dev", "B22_250"): "你好 世界\nni3 hao3 shi4 jie4\nn i3 h ao3 sh ix4 j ie4\n",
        ("test", "D22_750"): "早上 好\nzao3 shang4 hao3\nz ao3 sh ang4 h ao3\n",
    }
    for (split, utt), transcript in transcripts.items():
        for directory in ("data", split):
            write_audio(corpus / directory / f"{utt}.wav")
        (corpus / "data" / f"{utt}.wav.trn").write_text(transcript, encoding="utf-8")
        (corpus / split / f"{utt}.wav.trn").write_text(f"../data/{utt}.wav.trn\n")
    return tmp_path


@pytest.fixture
def mock_hifitts(tmp_path: Path) -> Path:
    """Create the tree that hi_fi_tts_v0.tar.gz extracts to.

    Reader 6097 has books in both partitions. The rows do not name the reader;
    one of them refers to an audio file that is not there.
    """
    corpus = tmp_path / "hi_fi_tts_v0"
    manifests: dict[str, list[tuple[str, str | None]]] = {
        "92_manifest_clean_train": [
            ("audio/92_clean/10425/secretagent_01_conrad_0001.flac", "Mr. Verloc,"),
            ("audio/92_clean/10425/secretagent_01_conrad_0002.flac", None),
            ("audio/92_clean/10425/secretagent_01_conrad_0003.flac", "missing"),
        ],
        "92_manifest_clean_dev": [
            ("audio/92_clean/10425/secretagent_01_conrad_0085.flac", "which,"),
        ],
        "6097_manifest_clean_train": [
            ("audio/6097_clean/14411/nada_lily_00_haggard_0003.flac", "my father,"),
        ],
        "6097_manifest_other_train": [
            ("audio/6097_other/15793/master_girl_11_wallis_0188.flac", "He ran."),
        ],
    }
    for name, rows in manifests.items():
        lines = []
        for path, normalized in rows:
            if normalized != "missing":
                write_audio(corpus / path)
            row = {"audio_filepath": path, "text": "plain text", "duration": 0.1}
            if normalized:
                row["text_normalized"] = normalized
            lines.append(json.dumps(row))
        (corpus / f"{name}.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def mock_fleurs(tmp_path: Path) -> Path:
    """Create what ``FleursRecipe.download()`` stores for one language.

    Rows are modelled on google/fleurs: the sentence id repeats for every speaker
    who read the sentence. The audio is inside the Arrow files, next to a file
    name without directory, as ``save_to_disk()`` leaves it.
    """
    datasets = pytest.importorskip("datasets")

    rows: dict[str, list[tuple[int, str, int]]] = {
        "train": [(903, "12006362228706452498", 1)],
        "validation": [(1590, "15158676295442294624", 0), (1590, "12952903060751652532", 1)],
    }
    features = datasets.Features(
        {
            "id": datasets.Value("int32"),
            "path": datasets.Value("string"),
            "audio": {"bytes": datasets.Value("binary"), "path": datasets.Value("string")},
            "transcription": datasets.Value("string"),
            "raw_transcription": datasets.Value("string"),
            "gender": datasets.ClassLabel(names=["male", "female", "other"]),
            "lang_id": datasets.ClassLabel(names=["cmn_hans_cn", "en_us"]),
        }
    )
    splits = {}
    for split, entries in rows.items():
        records = []
        for sentence_id, name, gender in entries:
            source = tmp_path / "source" / f"{name}.wav"
            write_audio(source, frequency=300 + 200 * gender)
            records.append(
                {
                    "id": sentence_id,
                    "path": f"/root/.cache/huggingface/downloads/extracted/7385/{name}.wav",
                    "audio": {"bytes": source.read_bytes(), "path": f"{name}.wav"},
                    "transcription": "the main local beer is number one",
                    "raw_transcription": "The main local beer is 'Number One'.",
                    "gender": gender,
                    "lang_id": 1,
                }
            )
        splits[split] = datasets.Dataset.from_list(records, features=features)
    root = tmp_path / "fleurs"
    # A plain struct until here: encoding an Audio feature needs torchcodec.
    dataset = datasets.DatasetDict(splits).cast_column("audio", datasets.Audio(16000))
    dataset.save_to_disk(str(root / "en_us"))
    return root
