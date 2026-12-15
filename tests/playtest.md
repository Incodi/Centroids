# Centroids Playtest

This playtest exercises the documented workflows from a clean, disposable
fixture. It is intentionally separate from the automated Vitest suite: it
requires a human to inspect generated Plotly output and, for downloader flows,
to interact with a desktop window and YouTube.

## Preparation

1. Use a disposable checkout or back up your data and output directories.
   Never use `--delete-vtt` on source files you cannot restore.
2. Install project requirements and run `python3 core/atlas_doctor.py`.
   Resolve any required-package failures before testing. Optional warnings
   (spaCy, PyEnchant, Leiden, NLTK corpora, or a cached model) are expected
   unless that optional feature is part of the test.
3. Ensure the configured sentence-transformer model is already cached, or
   allow the first run to download it. For an offline run, set
   `ATLAS_HF_LOCAL_FILES_ONLY=1` and confirm the model is cached first.
4. Create an isolated input directory with at least four text/channel
   directories, each containing at least three `.txt` transcripts. Include:
   - a normal transcript;
   - one very short transcript;
   - a transcript with a known 11-character video ID in its filename;
   - `metadata.json` records with varied upload dates, durations, and a live
     video; and
   - optional `tag.txt`, `hover_panel.txt`, and `hover_text.txt` files for
     hover and palette checks.
5. Keep fixture output paths outside the source fixture. Record the initial
   file count and hashes if testing the verified-delete flows.

## 1. CLI and source selection

1. Run `python3 core/atlas.py --help`. Confirm every option below appears and
   the examples and option names agree with the README:
   - source selection: folder names, `--txt-directory`, `--txt-depth`, and
     `--nltk-corpus`;
   - metadata filters: date, duration, live, and ignore list;
   - token limits: newest, first, per-video, per-file minimum, and total
     minimum;
   - centroid mode and word/video/stat corpus limits;
   - metric controls: fast, no-metrics, word-counts-only, perplexity,
     n-gram entropy, and fighting words;
   - model, chunk, and batch-size options;
   - HDBSCAN/Leiden and semantic/Burrows UMAP options;
   - cache, CSV, metrics CSV, HTML, color, focus, topic, niche, and capital
     representative options.
2. Run with both `--txt-directory` and `--nltk-corpus`. Confirm argparse exits
   with an error explaining that the two sources are mutually exclusive.
3. Run against a missing text directory and against an empty directory.
   Confirm the CLI reports the actual issue and does not create a success-
   shaped output.
4. Run `--txt-directory FIXTURE --txt-depth 1 --no-metrics` and confirm only
   root-level and one-level-deep `.txt` files are included. Increase depth
   and confirm the deeper fixture is then included.
5. When an NLTK corpus is installed locally, run one small corpus with
   `--nltk-corpus NAME --no-metrics`. Confirm document labels are stable and
   derived from corpus/file names. Do not treat a missing corpus as an app
   failure; the CLI should identify the missing corpus.

## 2. Transcript ingestion and filters

Run the same channel fixture in separate runs, changing one filter at a time:

1. Use `--date-from` and `--date-to` to include a known date range. Confirm a
   transcript with missing date metadata is excluded when a date filter is
   active.
2. Use `--duration-from` and `--duration-to`; confirm below-range and
   above-range videos are excluded and boundary values remain included.
3. Add `--exclude-live`; confirm both `is_live` and `was_live` records are
   excluded.
4. Create an ignore file containing a comment, blank line, 11-character ID,
   YouTube watch URL, and `youtu.be` URL. Run with `--ignore-urls`; confirm
   only those matching IDs are omitted.
5. Use `--min-tokens-per-file` to remove the short transcript. Confirm its
   tokens do not enter either the embedding or metrics corpus.
6. Compare `--token-limit N`, `--text-token-limit N`, and
   `--per-video-token-limit N` independently. Verify newest-token truncation,
   first-token truncation, and per-transcript truncation respectively.
7. Set `--min-tokens-total N` above one channel's total and confirm it is
   skipped. Repeat with `--embeddings-only-low-token` and confirm the low-
   token text can be visualized but has no ordinary metrics.
8. Use a custom transcript containing contractions, punctuation, and repeated
   words. Confirm tokenization is case-insensitive, punctuation does not
   create empty tokens, and counts match the fixture.

## 3. Metrics and embeddings

1. Run a small corpus with `--no-metrics`. Confirm embeddings, similarity,
   clustering, and maps are produced while metric work is skipped.
2. Run again with `--fast-mode`, then with `--word-counts-only`. Confirm the
   metric CSV contains only metrics appropriate to each mode and expensive
   metrics are absent.
3. Run with default metrics and compare representative count, lexical
   diversity, sentiment, and discourse metrics against the fixture text.
4. Run with `--calculate-perplexity` only when the language model is
   available; verify the model-loading message or actionable offline error.
5. Run with `--compute-ngram-entropy` and verify the n-gram columns appear.
   Confirm they are not computed when the flag is absent or fast mode excludes
   them.
6. Run with `--change-fword-to-stupid` on a disposable corpus containing the
   standalone token and derived forms. Confirm only standalone `fuck` changes
   and cache entries do not collide with the unmodified run.
7. If available, run each niche (`gaming`, `educational`) independently and
   together. Confirm the corresponding niche metrics become selectable and
   metric CSV columns; verify an unknown niche fails with an explicit error.

## 4. Centroids, clustering, and visualization

1. Run default video-centroid mode and a word-centroid run with
   `--centroid-mode word --centroid-words N`. Confirm changing centroid mode
   changes the representation while preserving the expected text labels.
2. In video mode, change `--centroid-videos` and `--stat-word-count`.
   Confirm centroid embedding and statistical corpus sizes change
   independently.
3. Run HDBSCAN with one and multiple `--cluster-variants`. Confirm cluster
   selectors and cluster metrics are present and each variant is selectable.
4. If Leiden dependencies are installed, run `--cluster-method leiden` with
   custom neighbor/resolution values; repeat with `--no-leiden-whiten`.
   Confirm missing optional dependencies produce a clear diagnostic instead
   of silently switching algorithms.
5. Run with custom semantic and Burrows UMAP neighbor, minimum-distance, and
   epoch values. Confirm the maps still contain every successful text and
   labels match the CSV.
6. Open the HTML output in a browser. Check zoom/pan, hover text, color-by
   selection, cluster selection, text list, and panel resizing/collapse/reset.
7. Run with `--focus-text NAME`. Check both Cosine and Burrows modes, neighbor
   ordering, and the option to hide texts outside the focused cluster.
8. Run with `--capital-cities`; confirm the corpus and per-cluster
   representatives are marked in semantic and Burrows maps.
9. Run with `--output-csv`, `--get-metrics-csv`, and `--output-html` pointed
   at new paths. Validate CSV headers, row count, nearest/farthest labels,
   metric values, and HTML contents. Confirm parent directories are created.
10. Run with fewer than two usable texts and with an empty/zero-vector
    profile. Confirm the app reports unavailable maps or handles degenerate
    data without producing NaN-driven crashes.

## 5. Cache lifecycle

1. Run once with caching enabled. Confirm cache files are created and outputs
   are correct.
2. Repeat the identical run. Confirm the cache is used and output contents
   remain equivalent.
3. Change a token-affecting filter and confirm the run does not reuse an
   incompatible entry.
4. Change only requested metrics and confirm compatible cached metrics are
   retained while missing metrics are computed.
5. Run `--clear-cache TEXT`, then `--clear-cache`. Confirm only the requested
   entries are removed, then that all entries are removed.
6. Run with `--no-cache` and confirm output is produced without reading or
   writing metric/embedding cache files.
7. Run with `--force-latest-cache` only on a disposable cache and verify the
   freshness bypass is clearly observable.

## 6. Burrows, topic modeling, and fighting words

1. Use texts with clearly different function-word distributions. Confirm the
   Burrows map is available, similarities differ from semantic similarities,
   and disagreement values are shown.
2. Include a text with no function words. Confirm it remains represented and
   the degenerate profile does not crash the Burrows map.
3. Run with `--compute-fighting-words` on at least two contrasting texts.
   Confirm the pre-scan occurs and peak/floor columns appear in the metrics
   output, CSV, and hover panel.
4. If Tomotopy is installed, run `--tomotopy-topics 2 --tomotopy-iterations
   20 --tomotopy-threads 1`. Confirm topic proportions/labels appear, then
   repeat with the same settings to exercise topic-cache loading.
5. If Tomotopy is absent, confirm the optional feature emits an actionable
   message and the rest of the run completes without topic columns.

## 7. Subtitle conversion and downloader

1. Prepare a small `.vtt` fixture containing timestamps, cue numbers, speaker
   labels, karaoke tags, duplicate consecutive lines, and a non-UTF-8
   character. Run `python3 core/batch_converter.py --channels FIXTURE`.
2. Confirm `.vtx` and `.txt` outputs contain cleaned text; repeated runs skip
   existing outputs; unrelated files are ignored; conversion failures are
   reported.
3. Test verified deletion with `--delete-vtt` only on copied fixtures:
   - one VTT whose VTX and non-empty TXT both exist should be deleted;
   - one with a missing VTX, missing TXT, or empty TXT must remain.
   Recheck hashes and confirm no other channel or source file changed.
4. Launch `python3 core/atlas_downloader.py`. Confirm the window opens,
   channel list add/remove/reorder, language and rate-limit settings,
   progress messages, stop behavior, and error messages work.
5. Exercise a small known channel only if network access and a valid
   downloader setup are available. Confirm downloaded VTTs are converted to
   VTX, metadata and archive entries are updated, and retry/duplicate
   behavior is safe. Do not interpret YouTube rate limits as a local test
   failure.
6. Run the batch subtitle converter again on the downloaded channel and
   confirm already-created outputs are skipped without corrupting metadata.

## 8. Health check and final cleanup

1. Run `python3 core/atlas_doctor.py`. Verify required-package status,
   platform/hardware status, optional dependency warnings, model-cache state,
   writable-cache checks, input-folder checks, and corpus size estimate when
   data exists.
2. Introduce one missing optional component in a disposable environment and
   confirm the doctor warns but exits successfully. A missing required
   dependency should be a failure with an install recommendation.
3. Compare the output/data/cache paths to the initial fixture inventory.
   Remove only the disposable fixture and generated outputs after confirming
   they are outside the source data.

## Automated coverage

Run `npm test`. Vitest invokes the Python integration probe against the real
Centroids modules; the probe uses temporary directories and stubs only the
optional ignored Gameologist import. It covers config safety/eligibility,
transcript tokenization and filtering, CLI parsing and directory depth,
niche registration, metric wiring, Burrows math, analysis orchestration and
CSV exports, cache merge/fingerprint/embedding behavior, VTT conversion and
verified deletion, downloader data helpers, and doctor reporting. Network
downloads, Tk GUI interaction, model downloads, and visual inspection remain
manual playtest steps.
