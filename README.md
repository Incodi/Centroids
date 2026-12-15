# Centroids

An advanced text analysis and visualization tool for comparing linguistic features across large text corpora. Built with YouTube channel analysis in mind, but supports NLTK corpora and custom text directories.

Check out the [wiki!](https://github.com/Incodi/Centroids/wiki)

## Table of Contents

- [Using the demo](#using-the-demo)
- [Key Features](#key-features)
- [Installation](#installation)
- [Docker](#docker)
- [Data layout](#data-layout)
  - [Example channel metadata](#example-channel-metadata)
  - [Converting downloaded subtitles](#converting-downloaded-subtitles)
  - [Subtitle Downloader GUI](#subtitle-downloader-gui)
- [CLI Usage](#cli-usage)
  - [Basic Syntax](#basic-syntax)
  - [Data Source Options](#data-source-options)
  - [Filtering Options (YouTube)](#filtering-options-youtube)
  - [Token Limits](#token-limits)
  - [Centroid Modes](#centroid-modes)
  - [Metric Computation Options](#metric-computation-options)
  - [Clustering & Dimensionality Reduction](#clustering--dimensionality-reduction)
  - [Embedding Model](#embedding-model)
  - [Output & Caching](#output--caching)
  - [Advanced Features](#advanced-features)
- [Examples](#examples)
- [Major Linguistic Features](#major-linguistic-features)
  - [Tomotopy Topic Modeling](#tomotopy-topic-modeling)
  - [Burrows Delta Stylistic Analysis](#burrows-delta-stylistic-analysis)
  - [SBERT (Sentence-BERT) Semantic Embeddings](#sbert-sentence-bert-semantic-embeddings)
  - [Focus Text Display](#focus-text-display)
- [Metric Categories](#metric-categories)
- [Output Files](#output-files)
- [Performance Tips](#performance-tips)
- [Troubleshooting](#troubleshooting)

## Using the demo

First check the doctor file to check if you have everything installed:

```bash
python core/atlas_doctor.py
# or if you have python 3:
python3 core/atlas_doctor.py
```

Then when everything is installed try the demo:

```bash
python core/atlas_demo.py
# or if you have python 3:
python3 core/atlas_demo.py
```

## Key Features

- **Interactive HTML Visualization**: Plotly-based interactive scatter plots for exploring text similarities.
- **Linguistic Metrics**: Lexical diversity, sentiment, discourse, stylometric, and optional domain-specific metrics.
- **Tomotopy Topic Modeling**: Optional LDA topic modeling with configurable topic count, iterations, and threads.
- **GUI Subtitle Downloader**: Built‑in Tkinter interface for downloading YouTube subtitles and managing channel data.
- **Stylistic Analysis**: Burrows Delta method for function‑word based authorship/style analysis.
- **Semantic Embeddings**: SBERT (Sentence-BERT) for semantic similarity mapping.
- **Focus Text Display**: Interactive similarity mapping to highlight relationships between texts.
- **Smart Caching**: Multi-level caching system to avoid redundant computations.
- **Centroid Modes**: Two aggregation strategies – by video count or by word count.
- **Clustering**: HDBSCAN or optional Leiden clustering, with multiple clustering variants.
- **UMAP Dimensionality Reduction**: Separate configurable semantic and Burrows-style maps.

## Installation

```bash
pip install numpy torch sentence-transformers transformers scipy scikit-learn umap-learn plotly lexicalrichness vaderSentiment
pip install nltk psutil orjson                                # Optional utilities
pip install spacy && python -m spacy download en_core_web_sm   # Optional spaCy metrics
pip install pyenchant                                         # Optional OOV metrics
pip install python-igraph leidenalg                           # Optional Leiden clustering
pip install tomotopy                                          # Optional topic modeling
```

Run the environment check with `python3 core/atlas_doctor.py` to see which required and optional packages are available. The first run may download the selected embedding model.

### Docker

Build the image from the repository root:

```bash
docker build -t centroids .
```

The image includes the Python dependencies, spaCy's English model, common NLTK corpora, and the default SBERT model. It uses CPU-only PyTorch. Start with `--help` to see the CLI options:

```bash
docker run --rm centroids --help
```

To analyze the default `data/input/` folder and keep the cache and generated files on the host:

```bash
mkdir -p data/input cache output
docker run --rm \
  -v "$PWD/data/input:/app/data/input:ro" \
  -v "$PWD/cache:/app/cache" \
  -v "$PWD/output:/output" \
  centroids \
  --date-from 20200101 --duration-from 8:00 --exclude-live \
  --centroid-mode video \
  --centroid-videos 100 --umap-neighbors 15 --umap-epochs 60 \
  --stat-word-count 1000000 --niche-words gaming \
  --cluster-method leiden --export-gameologist \
  --no-leiden-whiten --capital-cities --burrows-umap-neighbors 55 \
  --force-cache-same-stat --leiden-k-neighbors 20 \
  --output-html /output/centroids.html \
  --output-csv /output/centroids.csv
```

With no text names supplied, the CLI automatically processes each subdirectory in `data/input/`. The command above uses the first example from `commoncommands.txt`; replace its analysis options with another command's options as needed. Pass any other `core/atlas.py` arguments after `centroids`. The input directory is mounted read-only; remove `:ro` if a workflow needs to write there. Other NLTK corpora and embedding models are downloaded on demand. The Tkinter subtitle-downloader GUI is not available in the CLI container.

## Data layout

For the default YouTube-style source, organize one directory per text (such as a channel), with a `txt_files/` subfolder containing `.txt` transcripts (one per video or chapter). The application reads these from its default input location. Alternatively, use `--txt-directory` or `--nltk-corpus` to supply a different source.

```
INPUT_ROOT/
  text_one/
    txt_files/
      video1 [Video ID].txt
      video2 [Video ID].txt
      ...
    metadata.json         (optional — YouTube-style video metadata)
    tag.txt               (optional — short hover subtitle)
    hover_panel.txt       (optional — 2-4 hex colors for the hover-panel gradient)
    hover_text.txt        (optional — 2-4 hex colors for hover text and accents)
  text_two/
    txt_files/
      ...
```

### Example channel metadata

When using YouTube filters, provide yt-dlp-style metadata as a JSON list of video records. YouTube Data API responses use a different format.

```json
[
  {
    "id": "dQw4w9WgXcQ",
    "title": "I put my favorite channels into Centroids!",
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "upload_date": "20250905",
    "duration": 1917,
    "view_count": 12474,
    "like_count": 897,
    "comment_count": 65,
    "was_live": false,
    "is_live": false,
    "channel_name": "thename",
    "channel_id": "UCjs2omu0U4AO0kxhGIzfuni",
    "subscriber_count": 120,
    "category": "Science & Technology"
  },
  {
    "id": "dQw4w9WgXcR",
    "title": "What Youtuber is the most mathematically similar Youtuber to MrBeast?",
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcR",
    "upload_date": "20250902",
    "duration": 1147,
    "view_count": 14395,
    "like_count": 1100,
    "comment_count": 87,
    "was_live": false,
    "is_live": false,
    "channel_name": "thename",
    "channel_id": "UCjs2omu0U4AO0kxhGIzfuni",
    "subscriber_count": 120,
    "category": "Science & Technology"
  }
]
```

Each `.txt` file is treated as one document. In video-centroid mode, the N most recent eligible documents contribute to the text's centroid; in word-centroid mode, the selected number of tokens across the text contributes. YouTube date and duration filters use the metadata records. For non-YouTube sources, `--txt-directory` and `--nltk-corpus` do not require this layout.

### Converting downloaded subtitles

The subtitle downloader saves subtitle files for channel data. Convert available WebVTT subtitles to VTX and TXT with:

```bash
python3 core/batch_converter.py
```

To process selected channels or remove source VTT files only after verified conversion:

```bash
python3 core/batch_converter.py --channels channel_one channel_two
python3 core/batch_converter.py --delete-vtt
```

### Subtitle Downloader GUI

Centroids includes a built‑in Tkinter GUI for downloading YouTube subtitles and organising channel data. Launch it with:

```bash
python3 core/atlas_downloader.py
```

The GUI provides:

- A channel‑list manager (add, remove, reorder channels).
- Configurable subtitle language (`en` by default) and download rate limits.
- Automatic conversion of downloaded VTT files to VTX; run `batch_converter.py` to also create TXT transcripts.
- Integration with the `yt-dlp` downloader, including cookie and impersonation support.
- Progress logging and error handling.

Use the GUI to fetch subtitles interactively. `batch_converter.py` can also be run separately when converting existing WebVTT files.

## CLI Usage

### Basic Syntax

```bash
python3 core/atlas.py [text_folder_names...] [OPTIONS]
```

### Data Source Options

| Option | Description |
|--------|-------------|
| `texts` | Text folder names to process from the default YouTube-style source. |
| `--nltk-corpus NAME` | Compare texts from an NLTK corpus (e.g., `gutenberg`, `reuters`). |
| `--txt-directory PATH` | Compare `.txt` files from a directory (includes nested folders). |
| `--txt-depth N` | Max subdirectory depth for `--txt-directory` (default: 3). |

`--nltk-corpus` and `--txt-directory` are mutually exclusive. External text sources support word centroids, not video centroids.

### Filtering Options (YouTube)

| Option | Description |
|--------|-------------|
| `--date-from YYYYMMDD` | Include only videos from this date onwards. |
| `--date-to YYYYMMDD` | Include only videos up to this date. |
| `--duration-from HH:MM:SS` | Minimum video duration. |
| `--duration-to HH:MM:SS` | Maximum video duration. |
| `--exclude-live` | Exclude livestream videos. |
| `--ignore-urls PATH` | Ignore YouTube URLs or video IDs listed one per line in a text file. |

### Token Limits

| Option | Description |
|--------|-------------|
| `--token-limit N` | Use only the newest N tokens per text. |
| `--text-token-limit N` | Use only the first N tokens per text. |
| `--per-video-token-limit N` | Use only the first N tokens per video. |
| `--min-tokens-per-file N` | Skip files with fewer than N tokens. |
| `--min-tokens-total N` | Skip texts with fewer than N total tokens (alias: `--min-words`). |
| `--embeddings-only-low-token` | Generate embeddings for low‑token texts, skip metrics. |

### Centroid Modes

| Option | Description |
|--------|-------------|
| `--centroid-mode {video,word}` | `video`: aggregate embeddings from the N most recent videos; `word`: aggregate from the last N words in the corpus. |
| `--centroid-videos N` | Number of videos for video centroid (default: 10). |
| `--centroid-words N` | Number of words for word centroid (default: 1,000,000). |
| `--stat-word-count N` | Words for statistical metrics with video centroids. |

### Metric Computation Options

| Option | Description |
|--------|-------------|
| `--no-metrics` | Skip all metric calculations (embeddings/clustering only). |
| `--fast-mode` | Skip expensive metrics (fastest mode). |
| `--word-counts-only` | Compute only count‑style and regex‑pattern metrics. |
| `--calculate-perplexity` | Enable GPT‑2 perplexity calculation (slower). |
| `--compute-ngram-entropy` | Enable n‑gram cross‑entropy metrics (slower). |
| `--compute-fighting-words` | Enable fighting‑words peak/floor metrics. |

### Clustering & Dimensionality Reduction

| Option | Description |
|--------|-------------|
| `--cluster-method {hdbscan,leiden}` | Clustering algorithm (default: hdbscan). |
| `--leiden-resolution-min FLOAT` | Minimum Leiden resolution (default: 1.15). |
| `--leiden-resolution-max FLOAT` | Maximum Leiden resolution (default: 3.0). |
| `--leiden-k-neighbors N` | k‑NN graph neighbors for Leiden (default: 25). |
| `--no-leiden-whiten` | Disable PCA whitening before k‑NN (use for homogeneous datasets). |
| `--umap-neighbors N` | UMAP neighborhood size (auto: 5 for ≤30 items, else 50). |
| `--umap-min-dist FLOAT` | Minimum distance between points (default: 0.1; use 0 for tight groups). |
| `--umap-epochs N` | UMAP optimization epochs (default: 200). |
| `--burrows-umap-neighbors N` | Override UMAP neighborhood size for the Burrows map. |
| `--burrows-umap-min-dist FLOAT` | Override UMAP minimum distance for the Burrows map. |
| `--burrows-umap-epochs N` | Override UMAP epochs for the Burrows map. |
| `--cluster-variants N` | Number of clustering variants (default: 11 for ≤2000 items, else 1). |

### Embedding Model

| Option | Description |
|--------|-------------|
| `--embedding-model NAME` | SBERT model name (default: `BAAI/bge-small-en-v1.5`). Examples: `all-mpnet-base-v2`, `thenlper/gte-small`, `Alibaba-NLP/gte-modernbert-base`. |
| `--embedding-chunk-size N` | Override chunk size in model tokens. |
| `--embedding-min-chunk N` | Override minimum chunk size. |
| `--embedding-batch-size N` | Override batch size for encoding. |
| `--trained-model-path PATH` | Path to custom fine‑tuned SBERT model. |

### Output & Caching

| Option | Description |
|--------|-------------|
| `--output-csv PATH` | Set the similarity-results CSV output path. |
| `--get-metrics-csv` | Also export a separate CSV with one row per text and metric columns. |
| `--output-html PATH` | Set the interactive HTML visualization output path. |
| `--no-cache` | Disable embedding cache. |
| `--force-latest-cache` | Use newest cache file without freshness checks. |
| `--clear-cache [TEXT]` | Clear cache for specific text or all texts. |

Each channel directory may also contain an optional `tag.txt`, whose contents appear below its name in the visualization hover text. For custom hover styling, add `hover_panel.txt` and/or `hover_text.txt` to a channel directory. Put one `#RGB` or `#RRGGBB` color per line (2–4 colors). Panel colors blend from top to bottom in listed order. For hover text, the first color is its outline and the second is the text color. `hover_gradient.txt` is also accepted as a legacy alias for `hover_panel.txt`; invalid palette files are ignored with a warning.

### Advanced Features

| Option | Description |
|--------|-------------|
| `--tomotopy-topics N` | Train Tomotopy LDA model with N topics (0 disables). |
| `--tomotopy-iterations N` | Number of Tomotopy training iterations (default: 1000). |
| `--tomotopy-threads N` | Number of Tomotopy threads (default: min(8, CPU count)). |
| `--niche-words NICHE` | Enable an available domain-specific word-count metric set (repeatable; built-in sets include `gaming` and `educational`). |
| `--focus-text TEXT` | Focus text for similarity mapping. |
| `--color-by METRIC` | Metric to use for colouring the visualization. |
| `--compute-fighting-words` | Enable corpus-wide distinctive-word peak and floor metrics (requires a pre-scan). |
| `--capital-cities` | Mark representative texts for clusters and for the whole corpus in the visualization. |
| `--change-fword-to-stupid` | Replace standalone “fuck” tokens before embedding and metric calculation. |
| `--export-gameologist` | Export semantic and Burrows similarity data for the companion Gameologist project. |

## Examples

### YouTube Channel Analysis (Video Centroid)

```bash
python3 core/atlas.py \
  --date-from 20200101 \
  --duration-from 08:00:00 \
  --exclude-live \
  --centroid-mode video \
  --centroid-videos 200 \
  --stat-word-count 1000000 \
  --fast-mode \
  --embeddings-only-low-token
```

### YouTube Channel Analysis (Word Centroid)

```bash
python3 core/atlas.py \
  --date-from 20200101 \
  --duration-from 08:00:00 \
  --exclude-live \
  --centroid-mode word \
  --token-limit 1000000 \
  --stat-word-count 1000000 \
  --fast-mode \
  --embeddings-only-low-token
```

### NLTK Corpus Analysis

```bash
python3 core/atlas.py --nltk-corpus gutenberg --no-metrics
python3 core/atlas.py --nltk-corpus reuters --centroid-mode word
```

### Custom Text Directory

```bash
python3 core/atlas.py --txt-directory ./documents --txt-depth 2
```

### Small Corpora (Tight UMAP)

```bash
python3 core/atlas.py --nltk-corpus gutenberg \
  --umap-neighbors 5 --umap-min-dist 0
```

### Tomotopy Topic Modeling

```bash
python3 core/atlas.py --tomotopy-topics 20 --tomotopy-iterations 2000
```

## Major Linguistic Features

### Tomotopy Topic Modeling

Tomotopy is an optional LDA implementation for discovering topics in the corpus. Install the `tomotopy` package to use it.

**Usage**: `--tomotopy-topics N` where N is the number of topics (0 disables).

**Additional options**:

- `--tomotopy-iterations N` – training iterations (default: 1000).
- `--tomotopy-threads N` – number of threads (default: min(8, CPU count)).

Topic proportions and labels are included as selectable metrics in the HTML visualization.

### Burrows Delta Stylistic Analysis

Burrows Delta is a stylometric method that analyzes function word usage to identify authorship or stylistic differences.

**Key Features**:

- Uses a curated list of function words (pronouns, articles, prepositions, auxiliary verbs, fillers).
- Expands contractions (e.g., "I'm" → "I am").
- Computes normalized frequency profiles for each text.
- Calculates stylistic distance matrices.
- Provides a separate experimental map with stylistic similarity, cluster variants, and focus-text exploration.
- Includes distance-from-center and semantic/stylistic disagreement metrics.

**Burrows Function Words (You can customize this list in `core/atlas.py` `BURROWS_FUNCTION_WORDS`)**:

- Pronouns: I, you, he, she, it, we, they, me, him, her, us, them
- Possessives: my, your, his, its, our, their, mine, yours, ours, theirs
- Auxiliary verbs: be, is, am, are, was, were, been, being, have, has, had, do, does, did
- Modals: will, would, shall, should, can, could, may, might, must
- Prepositions/conjunctions: to, of, and, a, in, that, for, not, on, with, as, at, but, by, from, or, an
- Fillers: oh, yeah, yes, okay, like, well, uh, um, right, mhm

**Focus Text Integration**: In the HTML visualization, you can select "Burrows" as the similarity mode when using the Focus Text feature to find texts with similar stylistic profiles.

### SBERT (Sentence-BERT) Semantic Embeddings

SBERT generates dense vector representations of text that capture semantic meaning, enabling similarity‑based clustering and visualization.

**Supported Models**:

- `BAAI/bge-small-en-v1.5` (default): Fast, good balance of speed/accuracy. Great accuracy for a small model.
- `all-MiniLM-L12-v2`: Fast, good balance of speed/accuracy.
- `all-mpnet-base-v2`: Higher accuracy, slower.
- `thenlper/gte-small`: Excellent performance, efficient.
- `Alibaba-NLP/gte-modernbert-base`: Large context window (8192 tokens), state‑of‑the‑art.

**Embedding Process**:

1. Text is chunked into segments (size depends on model context window).
2. Each chunk is encoded using the SBERT model.
3. Chunk embeddings are averaged to create a text‑level embedding.
4. Embeddings are used for:
   - UMAP dimensionality reduction.
   - Clustering (HDBSCAN/Leiden).
   - Cosine similarity calculations.
   - Focus text neighbour finding.

**Performance Tips**:

- Use `--fast-mode` for quick iterations.
- `gte-modernbert-base` is recommended for large contexts.
- The default batch size is device-aware; override it with `--embedding-batch-size` if needed.

### Focus Text Display

The Focus Text feature enables interactive similarity mapping to explore relationships between texts.

**CLI Usage**: `--focus-text TEXT_NAME`

**HTML Interface**:

1. Click the "Focus Text" button in the visualization.
2. Enter a text name to focus on.
3. Choose similarity mode:
   - **Cosine**: Semantic similarity (SBERT embeddings).
   - **Burrows**: Stylistic similarity (function‑word profiles).
4. Optionally enable "Hide texts outside focused text cluster" to explore how clustering relates to semantic neighborhoods.
5. Identify outliers or unexpected connections.

## Metric Categories

### Core Linguistic Metrics

- **TTR**: Type‑Token Ratio.
- **Fighting Words**: Monroe log‑odds z‑scores for distinctive vocabulary.
- **Compression**: LZMA compression ratios (normalized and windowed).
- **N‑gram Entropy**: 2‑gram and 3‑gram cross‑entropy.
- **MTLD/MATTR**: Lexical diversity measures.
- **Average Words per Video**: For video centroid mode.

### Lexical Diversity

- **Yule's K**: Vocabulary richness statistic.
- **Average Word Length**: Character‑level measure.
- **Word Burstiness**: Gini coefficient of word frequency distribution.
- **Semantic Disparity**: Spread of word meanings.
- **Unique Bigrams/Trigrams**: N‑gram diversity.
- **Hapax/Dis Legomena**: Words used once or twice.

### Sentiment & Tone

- **VADER Positivity**: Positive sentiment ratio.
- **VADER Volatility**: Sentiment variance.
- **Perplexity**: GPT‑2 language model perplexity (requires model).

### Syntactic Patterns

- **Self‑Mention Count**: First‑person pronouns.
- **Hedge Word Count**: Uncertainty markers (maybe, perhaps, probably).
- **Subordinate/Coordinate Clause Counts**: Conjunction usage.
- **Latinate Word Ratio**: Greek/Latin morphological patterns.

### Discourse Markers

- **Family Exclamations**: G‑rated exclamations.
- **Vulnerability Count**: Expressions of uncertainty/weakness.
- **Simile Count**: Comparative expressions.
- **Color Mentions**: Color word usage.
- **Discussion Commentary**: Dialogue markers.
- **Articles/Demonstratives/Possessives**: Determiner patterns.
- **Quantifiers**: Quantity expressions.
- **Gerunds**: Present participles.
- **Deictic Spatial/Temporal**: Pointing language (here, there, now, then).
- **Elaboration/Explanation**: Explanatory structures.
- **Narration/Continuation**: Action‑based narrative markers.

### Cross‑Modal Similarity

- **Burrows/Cosine Disagreement**: Disagreement between stylistic and semantic similarity.

## Output Files

### CSV Output (`--output-csv`)

Contains up to 100 nearest and farthest text matches for each text, with cosine similarities. When `--compute-fighting-words` is enabled, it also includes the peak and floor distinctive words.

### HTML Output (`--output-html`)

Interactive Plotly visualization with:

- UMAP scatter plot coloured by selected metric.
- Hover tooltips with text details.
- Cluster assignments.
- Focus text panel for similarity mapping.
- Metric selection dropdown.
- Clustering variant selector.
- Experimental Burrows map when enough texts have style profiles.
- Optional cluster and corpus representatives with `--capital-cities`.

Add `--get-metrics-csv` to write a separate table of computed metric values.

## Performance Tips

1. **Use caching**: The cache system dramatically speeds up repeated runs.
2. **Fast mode**: `--fast-mode` skips expensive metrics for quick iterations.
3. **Word counts only**: `--word-counts-only` for rapid regex‑based metrics.
4. **Limit tokens**: Use `--token-limit` to focus on recent content.
5. **Batch size**: Auto‑adjusted for device, but can be overridden.
6. **Fighting words**: `--compute-fighting-words` performs an additional corpus-wide scan.
7. **UMAP parameters**: Reduce `--umap-epochs` for faster visualization.

## Troubleshooting

- **CUDA out of memory**: Batch size auto‑reduces; try smaller `--embedding-batch-size`.
- **spaCy not found**: Run `pip install spacy && python -m spacy download en_core_web_sm`.
- **Hugging Face model not found**: Centroids uses the local Hugging Face cache when available and downloads missing model files automatically. Set `ATLAS_HF_LOCAL_FILES_ONLY=1` to require cache-only loading for offline use. Alternatively, pre-cache the configured embedding model (and `distilgpt2` when using `--calculate-perplexity`) before running offline.
