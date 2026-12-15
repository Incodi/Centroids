import contextlib
import csv
import io
import json
import math
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "core"
sys.path.insert(0, str(CORE))

# Keep the optional, gitignored Gameologist integration outside this test run.
gameologist_stub = types.ModuleType("atlas_gameologist")
gameologist_stub.GameologistExporter = None
sys.modules["atlas_gameologist"] = gameologist_stub

import numpy as np

from helpers.atlas_config import (
    MetricConfig,
    escape_for_javascript,
    escape_html_attribute,
    extract_video_id,
    get_embedding_model_profile,
    hms_to_seconds,
    load_ignore_urls,
    resolve_embedding_model_name,
    sanitize_filename,
    validate_text_name,
)
from helpers.atlas_processor import TextProcessor
from helpers.atlas_cache import SimpleCache
from helpers.vtt_helper import VTTSegment
import batch_converter
import atlas
import atlas_downloader
import atlas_doctor


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _processor_report(tmp):
    base = tmp / "processor"
    processor = TextProcessor(
        base,
        chunk_size=3,
        min_chunk=2,
        change_fword_to_stupid=True,
    )
    replacement_tokens = processor.tokenize("fuck fucker fucking fuck's")
    chunking = processor.chunk(["one", "two", "three", "four", "five"])

    channel_dir = base / "data" / "input" / "channel"
    transcripts = channel_dir / "txt_files"
    records = [
        ("vid00000001", "old alpha beta gamma", "20200101", 360, False),
        ("vid00000002", "valid omega psi chi", "20240102", 300, False),
        ("vid00000003", "tiny", "20240103", 300, False),
        ("vid00000004", "live alpha beta", "20240104", 300, True),
        ("vid00000005", "ignored alpha beta", "20240105", 300, False),
        ("vid00000006", "long alpha beta", "20240106", 3600, False),
    ]
    metadata = []
    for video_id, content, upload_date, duration, is_live in records:
        _write(transcripts / f"clip [{video_id}].txt", content)
        metadata.append({
            "id": video_id,
            "upload_date": upload_date,
            "duration": duration,
            "is_live": is_live,
        })
    _write(channel_dir / "metadata.json", json.dumps(metadata))

    filters = {
        "date_from": "20240101",
        "date_to": "20241231",
        "duration_from": "00:02:00",
        "duration_to": "00:10:00",
        "exclude_live": True,
        "min_tokens_per_file": 2,
    }
    filtered = processor.get_tokens("channel", filters, {"vid00000005"})
    newest = processor.get_tokens(
        "channel",
        {"date_from": "20240102", "date_to": "20240102", "token_limit": 2},
        set(),
    )
    first = processor.get_tokens(
        "channel",
        {"date_from": "20240102", "date_to": "20240102", "text_token_limit": 2},
        set(),
    )
    per_video = processor.get_tokens(
        "channel",
        {"date_from": "20240102", "date_to": "20240102", "per_video_token_limit": 3},
        set(),
    )
    processor.set_external_documents({
        "external": ("one two three four five", "fixture-source")
    })
    external = processor.get_tokens(
        "external",
        {"per_video_token_limit": 4, "token_limit": 2},
        set(),
    )

    def summarize(result):
        return {
            "tokens": result[0],
            "filesProcessed": result[2],
            "videoIds": result[3],
        }

    return {
        "replacementTokens": replacement_tokens,
        "chunking": chunking,
        "filtered": summarize(filtered),
        "newestLimit": summarize(newest),
        "firstLimit": summarize(first),
        "perVideoLimit": summarize(per_video),
        "external": summarize(external),
    }


def _configuration_report(tmp):
    ignore_file = tmp / "ignore.txt"
    _write(
        ignore_file,
        "# comment\n"
        "https://youtu.be/vid00000001\n"
        "https://www.youtube.com/watch?v=vid00000002\n"
        "\n",
    )
    return {
        "sanitized": sanitize_filename(" ../Bad/Name\0? "),
        "validNameAccepted": validate_text_name("a normal name"),
        "traversalRejected": not validate_text_name("../outside"),
        "escapedAttribute": escape_html_attribute('<img src="x">'),
        "escapedJavascript": escape_for_javascript("line\n<script>"),
        "resolvedModel": resolve_embedding_model_name("bge-small"),
        "modelContextWindow": get_embedding_model_profile(
            "BAAI/bge-small-en-v1.5"
        )["context_window"],
        "durationSeconds": hms_to_seconds("01:02:03"),
        "extractedVideoId": extract_video_id("clip [vid00000002].txt"),
        "ignoredIds": sorted(load_ignore_urls(str(ignore_file))),
        "ngramFastModeDisabled": MetricConfig.is_metric_eligible(
            "ngram_entropy_2", False, False, True, True
        ),
        "ngramEnabled": MetricConfig.is_metric_eligible(
            "ngram_entropy_2", False, False, True, False
        ),
    }


def _cli_report(tmp):
    parser = atlas._arg_parser()
    external_root = tmp / "external"
    _write(external_root / "root.txt", "root document")
    _write(external_root / "sub" / "one.txt", "nested document")
    _write(external_root / "sub" / "deep" / "two.txt", "too deep")

    args = parser.parse_args([
        "--txt-directory", str(external_root),
        "--txt-depth", "1",
        "--date-from", "20240101",
        "--date-to", "20241231",
        "--duration-from", "00:02:00",
        "--duration-to", "00:10:00",
        "--exclude-live",
        "--token-limit", "50",
        "--text-token-limit", "40",
        "--per-video-token-limit", "30",
        "--no-cache",
        "--fast-mode",
        "--get-metrics-csv",
        "--centroid-mode", "word",
        "--centroid-words", "17",
        "--cluster-method", "leiden",
        "--cluster-variants", "3",
        "--focus-text", "Alpha",
        "--color-by", "TTR",
        "--capital-cities",
        "--niche-words", "gaming",
        "--niche-words", "educational",
    ])
    docs = atlas._load_external(args, parser)
    mutual_exclusion = False
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args([
                "--nltk-corpus", "gutenberg",
                "--txt-directory", str(external_root),
            ])
    except SystemExit as exc:
        mutual_exclusion = exc.code == 2

    metrics_before = set(MetricConfig.METRICS)
    with contextlib.redirect_stdout(io.StringIO()):
        atlas._apply_niche(args, parser)
    from metricsmixin import atlas_educational, atlas_gaming
    gaming_metrics_added = set(MetricConfig.METRICS) - metrics_before

    return {
        "parsed": {
            "source": "txt-directory" if args.txt_directory else "nltk",
            "depth": args.txt_depth,
            "centroidMode": args.centroid_mode,
            "centroidWords": args.centroid_words,
            "clusterMethod": args.cluster_method,
            "clusterVariants": args.cluster_variants,
            "focusText": args.focus_text,
            "metricsCsv": args.get_metrics_csv,
            "fastMode": args.fast_mode,
            "excludeLive": args.exclude_live,
            "nicheWords": args.niche_words,
        },
        "mutuallyExclusiveSourcesRejected": mutual_exclusion,
        "externalDocuments": [
            {"label": key, "content": value[0]}
            for key, value in sorted(docs.items())
        ],
        "nicheMetricsRegistered": {
            "gaming": bool(gaming_metrics_added & set(atlas_gaming.GAMING_METRIC_CONFIGS)),
            "educational": bool(
                set(atlas_educational.get_educational_metric_names())
                <= set(MetricConfig.METRICS)
            ),
        },
    }


def _analysis_report(tmp):
    classifier = atlas.TextClassifier
    captured_warnings = io.StringIO()
    with contextlib.redirect_stdout(captured_warnings):
        classifier.validate_metric_wiring()

    profile = classifier._burrows_profile(["i", "i", "and", "you"])
    profiles = {
        "Text A": classifier._burrows_profile(["i", "i", "and"]),
        "Text B": classifier._burrows_profile(["you", "you", "but"]),
        "Text C": classifier._burrows_profile(["we", "we", "of"]),
    }
    texts = list(profiles)
    distance, valid = classifier._burrows_dist(profiles, texts)
    embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    disagreement = classifier._burrows_scores(distance, valid, embeddings, texts)
    semantic_capitals = classifier._semantic_capitals(
        embeddings, [0, 0, 1], texts
    )
    expanded = classifier._expand_burrows_distance_matrix(
        4, distance, valid
    )
    small = atlas.TextClassifier.__new__(atlas.TextClassifier)
    small_layouts = {
        "zero": list(small._burrows_reduce_dimensions(np.empty((0, 0)), 0).shape),
        "one": list(small._burrows_reduce_dimensions(np.zeros((1, 1)), 1).shape),
        "two": list(small._burrows_reduce_dimensions(np.array([[0, 1], [1, 0]]), 2).shape),
    }
    metric_names = [name for name in ("TTR", "unique_words_count") if name in MetricConfig.METRICS]
    word_count_classifier = atlas.TextClassifier.__new__(atlas.TextClassifier)
    distinct_count = word_count_classifier._compute_unique_words_count(
        ["Hello", "hello", "world", "I", "can't", "123"]
    )

    csv_path = tmp / "similarities.csv"
    metrics_path = tmp / "similarities_metrics.csv"

    class PipelineProbe(atlas.TextClassifier):
        def __init__(self):
            self.no_metrics = True
            self.compute_fighting_words = False
            self.tomotopy_num_topics = 0
            self.tomotopy_topic_proportions = {}
            self.tomotopy_topic_labels = {}
            self.cluster_method = "hdbscan"
            self.active_metric = None
            self.embeddings = {}
            self.processor = SimpleNamespace(
                external_documents={"fixture": ("fixture", "fixture-id")}
            )
            self._fighting_words_peak_unigrams = {}
            self._fighting_words_floor_unigrams = {}
            self._fighting_words_peak_unigrams_centroid = {}
            self._fighting_words_floor_unigrams_centroid = {}
            self.visualization = None

        def _target_metrics(self, **kwargs):
            return []

        def process_text(self, text, **kwargs):
            vectors = {
                "Text A": [1.0, 0.0, 0.0],
                "Text B": [0.9, 0.1, 0.0],
                "Text C": [0.0, 1.0, 0.0],
            }
            token_sets = {
                "Text A": ["i", "i", "and"],
                "Text B": ["you", "you", "but"],
                "Text C": ["we", "we", "of"],
            }
            self.embeddings[text] = np.asarray(vectors[text], dtype=np.float32)
            return {
                "_burrows_rate_profile": classifier._burrows_profile(token_sets[text])
            }

        def _cluster_variants(self, embeddings, indices, **kwargs):
            return {"cluster": [0, 0, 1]}

        def _cluster_burrows_variants(self, *args, **kwargs):
            return {"burrows_cluster": [0, 0, 1]}

        def _build_burrows_layout(self, texts, style_profiles):
            return [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]

        def _build_burrows_word_frequencies(self, texts, style_profiles):
            return {}

        def reduce_dims(self, embeddings, n_texts):
            return np.arange(n_texts * 2, dtype=np.float32).reshape(n_texts, 2)

        def visualize(self, reduced, texts, metrics_data, active_metric, output_html, *args, **kwargs):
            self.visualization = {
                "texts": texts,
                "reducedShape": list(reduced.shape),
                "metrics": sorted(metrics_data),
                "focusText": kwargs.get("focus_text"),
                "htmlPath": output_html,
            }

    pipeline = PipelineProbe()
    pipeline.run(
        ["Text C", "Text A", "Text B"],
        str(csv_path),
        str(tmp / "map.html"),
        cluster_variants=2,
        focus_text="Text A",
        get_metrics_csv=True,
    )
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    with metrics_path.open(newline="", encoding="utf-8") as file:
        metric_rows = list(csv.reader(file))

    return {
        "metricWiringWarnings": captured_warnings.getvalue(),
        "burrowsProfile": {
            "i": float(profile[classifier.BURROWS_FUNCTION_WORDS.index("i")]),
            "and": float(profile[classifier.BURROWS_FUNCTION_WORDS.index("and")]),
        },
        "distance": {
            "shape": list(distance.shape),
            "diagonal": np.diag(distance).tolist(),
            "symmetric": bool(np.allclose(distance, distance.T)),
        },
        "disagreementCount": sum(math.isfinite(value) for value in disagreement.values()),
        "semanticCapitals": semantic_capitals,
        "expandedDistance": {
            "shape": list(expanded.shape),
            "symmetric": bool(np.allclose(expanded, expanded.T)),
            "finite": bool(np.isfinite(expanded).all()),
            "zeroDiagonal": bool(np.allclose(np.diag(expanded), 0)),
        },
        "smallCorpusLayouts": small_layouts,
        "distinctWordCount": distinct_count,
        "dynamicMetricNames": metric_names,
        "pipeline": {
            "successfulTexts": pipeline.successful,
            "csvHeader": rows[0][:5],
            "nearestToA": rows[1][1],
            "metricsCsvHeader": metric_rows[0],
            "metricsCsvRows": len(metric_rows),
            "visualization": pipeline.visualization,
            "similarityShape": list(pipeline.similarity_matrix.shape),
            "burrowsSimilarityShape": list(pipeline.burrows_similarity_matrix.shape),
        },
    }


def _cache_report(tmp):
    cache = SimpleCache(str(tmp / "metrics-cache"))
    video_ids = ["vid00000001"]
    first_filters = {"centroid_mode": "word", "metric_signature": "before"}
    second_filters = {"centroid_mode": "word", "metric_signature": "after"}
    cache.save(
        "Sample",
        first_filters,
        {"TTR": 0.5},
        video_ids,
        token_count=3,
        chunk_count=1,
        chunk_embs=np.asarray([[0.6, 0.8]], dtype=np.float32),
        mean_emb=np.asarray([0.6, 0.8], dtype=np.float32),
        chunks=["one two three"],
    )
    cache.save(
        "Sample",
        second_filters,
        {"MATTR": 0.75},
        video_ids,
        token_count=3,
        chunk_count=1,
    )
    loaded = cache.load(
        "Sample",
        second_filters,
        video_ids,
        expected_token_count=3,
    )
    disk_loaded = SimpleCache(str(tmp / "metrics-cache")).load(
        "Sample",
        second_filters,
        video_ids,
        expected_token_count=3,
    )
    stale = cache.load(
        "Sample",
        second_filters,
        ["vid00000002"],
        expected_token_count=3,
    )
    invalid_path_count = len(list((tmp / "metrics-cache").iterdir()))
    cache.save("../invalid", second_filters, {"TTR": 1.0}, video_ids, 3, 0)
    invalid_rejected = len(list((tmp / "metrics-cache").iterdir())) == invalid_path_count

    cache.save(
        "Changed",
        second_filters,
        {"TTR": 0.5},
        ["vid00000001"],
        token_count=3,
        chunk_count=1,
        chunk_embs=np.asarray([[0.6, 0.8]], dtype=np.float32),
        mean_emb=np.asarray([0.6, 0.8], dtype=np.float32),
        chunks=["one two three"],
    )
    cache.save(
        "Changed",
        second_filters,
        {"MATTR": 0.75},
        ["vid00000002"],
        token_count=3,
        chunk_count=1,
    )
    changed_corpus = SimpleCache(str(tmp / "metrics-cache")).load(
        "Changed",
        second_filters,
        ["vid00000002"],
        expected_token_count=3,
    )
    cache.clear("Sample")
    cache.clear("Changed")
    return {
        "mergedMetrics": loaded["metrics"],
        "memoryEmbedding": loaded["mean_emb"],
        "diskEmbedding": disk_loaded["mean_emb"],
        "staleFingerprintRejected": stale is None,
        "invalidNameRejected": invalid_rejected,
        "changedCorpusEmbeddingRejected": changed_corpus["mean_emb"] is None,
        "changedCorpusMetrics": changed_corpus["metrics"],
        "cleared": not list((tmp / "metrics-cache").iterdir()),
    }


def _subtitle_report(tmp):
    source_dir = tmp / "vtt"
    vtx_dir = tmp / "vtx"
    source = source_dir / "sample.vtt"
    _write(
        source,
        "WEBVTT\n\n"
        "Kind: captions\nLanguage: en\n\n"
        "1\n00:00:00.000 --> 00:00:01.000\n"
        "ALICE: Hello there\nALICE: Hello there\n\n"
        "2\n00:00:01.000 --> 00:00:02.000\n"
        "<00:00:01.000><c>We are</c> ready\n",
    )
    (source_dir / "broken.vtt").mkdir(parents=True)
    converter = VTTSegment()
    first = converter.convert_vtt_directory_to_vtx(str(source_dir), str(vtx_dir))
    vtx_content = (vtx_dir / "sample.vtx").read_text(encoding="utf-8")
    second = converter.convert_vtt_directory_to_vtx(str(source_dir), str(vtx_dir))

    txt_dir = tmp / "txt"
    clean_source_dir = tmp / "clean-vtt"
    _write(clean_source_dir / "sample.vtt", source.read_text(encoding="utf-8"))
    txt_result = batch_converter.convert_vtt_directory_to_txt(
        str(clean_source_dir), str(txt_dir)
    )
    txt_content = (txt_dir / "sample.txt").read_text(encoding="utf-8")

    legacy_source = source_dir / "legacy.vtt"
    legacy_source.write_bytes(
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\ncaf\u00e9\n".encode("latin-1")
    )
    legacy_output = vtx_dir / "legacy.vtx"
    converter.convert_single_vtt_to_vtx(str(legacy_source), str(legacy_output))

    failed_source = tmp / "failed-vtt"
    (failed_source / "broken.vtt").mkdir(parents=True)
    txt_failure = batch_converter.convert_vtt_directory_to_txt(
        str(failed_source), str(tmp / "failed-txt")
    )

    delete_vtt = tmp / "delete" / "vtt_files"
    delete_txt = tmp / "delete" / "txt_files"
    delete_vtx = tmp / "delete" / "vtx_files"
    _write(delete_vtt / "verified.vtt", "source")
    _write(delete_vtt / "unverified.vtt", "source")
    _write(delete_vtt / "missing-vtx.vtt", "source")
    _write(delete_txt / "verified.txt", "transcript")
    _write(delete_txt / "unverified.txt", "")
    _write(delete_txt / "missing-vtx.txt", "transcript")
    _write(delete_vtx / "verified.vtx", "transcript")
    _write(delete_vtx / "unverified.vtx", "transcript")
    deleted = batch_converter._verified_delete_vtt_files(
        str(delete_vtt), str(delete_txt), str(delete_vtx)
    )

    scan_root = tmp / "scan"
    _write(scan_root / "data" / "input" / "alpha" / "vtt_files" / "one.vtt", "x")
    _write(scan_root / "data" / "input" / ".hidden" / "vtt_files" / "two.vtt", "x")
    _write(scan_root / "data" / "input" / "not-a-channel", "x")
    channels = batch_converter.find_all_channels_with_vtt(str(scan_root))

    return {
        "vtxContent": vtx_content,
        "vtxFirstRun": first,
        "vtxSecondRun": second,
        "txtContent": txt_content,
        "txtResult": txt_result,
        "legacyEncoding": legacy_output.read_text(encoding="utf-8"),
        "txtFailure": txt_failure,
        "verifiedDelete": {
            "deleted": deleted,
            "verifiedSourceRemains": (delete_vtt / "verified.vtt").exists(),
            "unverifiedSourceRemains": (delete_vtt / "unverified.vtt").exists(),
            "missingVtxSourceRemains": (delete_vtt / "missing-vtx.vtt").exists(),
        },
        "channelScan": sorted(channel["handle"] for channel in channels),
    }


def _downloader_report(tmp):
    downloader_class = atlas_downloader.SubtitleDownloader
    downloader = downloader_class.__new__(downloader_class)
    messages = []
    downloader.send_message = lambda kind, message: messages.append((kind, message))
    parsed_handles = downloader.parse_handles_from_text(
        "[1/3] Processing: alpha\nBETA,\nALPHA;\n"
    )
    downloader.batch_filter_handles = ["beta", "missing", "ALPHA"]
    filtered_channels = downloader.apply_batch_filter(["Alpha", "Beta", "Gamma"])
    url_from_metadata = downloader.build_channel_url(
        "sample", [{"channel_id": "UC123"}]
    )
    fallback_url = downloader.build_channel_url("@sample", [])
    entries = downloader._normalize_entries([
        {"id": "first", "title": "Original"},
        {"id": "first", "title": "Duplicate"},
        None,
        {"title": "Missing ID"},
        {"id": "second"},
    ])

    channel_dir = tmp / "downloader"
    vtt_dir = channel_dir / "vtt_files"
    vtx_dir = channel_dir / "vtx_files"
    txt_dir = channel_dir / "txt_files"
    _write(vtt_dir / "verified.vtt", "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nverified words\n")
    _write(vtt_dir / "unverified.vtt", "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nunverified words\n")
    (vtt_dir / "failed.vtt").mkdir(parents=True)
    _write(txt_dir / "verified.txt", "verified words")
    old_delete = atlas_downloader.DELETE_VTT_AFTER_CONVERT
    old_remove_empty = atlas_downloader.REMOVE_EMPTY_VTT_DIR
    try:
        atlas_downloader.DELETE_VTT_AFTER_CONVERT = True
        atlas_downloader.REMOVE_EMPTY_VTT_DIR = False
        downloader._finalize_vtx_transcripts(str(channel_dir))
    finally:
        atlas_downloader.DELETE_VTT_AFTER_CONVERT = old_delete
        atlas_downloader.REMOVE_EMPTY_VTT_DIR = old_remove_empty

    return {
        "parsedHandles": parsed_handles,
        "filteredChannels": filtered_channels,
        "channelUrlFromMetadata": url_from_metadata,
        "fallbackChannelUrl": fallback_url,
        "normalizedIds": [entry["id"] for entry in entries],
        "formatDate": downloader.format_date("20250905"),
        "formatNumber": downloader.format_number(12345),
        "verifiedVttDeleted": not (vtt_dir / "verified.vtt").exists(),
        "unverifiedVttRemains": (vtt_dir / "unverified.vtt").exists(),
        "failedVttRemains": (vtt_dir / "failed.vtt").exists(),
    }


def _doctor_report():
    python_checks = atlas_doctor.check_python()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        atlas_doctor.print_report([
            ("warn", "sample", "missing", "sample warning", "install the sample"),
        ])
    return {
        "pythonChecks": len(python_checks),
        "pythonStatus": python_checks[0][0],
        "reportIncludesFix": "install the sample" in printed.getvalue(),
    }


def main():
    with tempfile.TemporaryDirectory(prefix="centroids-vitest-") as temp_dir:
        tmp = Path(temp_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            report = {
                "configuration": _configuration_report(tmp),
                "processor": _processor_report(tmp),
                "cli": _cli_report(tmp),
                "analysis": _analysis_report(tmp),
                "cache": _cache_report(tmp),
                "subtitles": _subtitle_report(tmp),
                "downloader": _downloader_report(tmp),
                "doctor": _doctor_report(),
            }
        print(json.dumps(_jsonable(report), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
