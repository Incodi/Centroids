import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const python = process.env.PYTHON || 'python3';
let report;

beforeAll(() => {
  const output = execFileSync(
    python,
    [path.join(root, 'tests', 'python_bridge.py')],
    {
      cwd: root,
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
      timeout: 180_000,
    },
  );
  report = JSON.parse(output.trim().split(/\r?\n/).at(-1));
}, 180_000);

describe('Centroids functional regression coverage', () => {
  it('validates names, output escaping, model profiles, and metric eligibility', () => {
    expect(report.configuration).toMatchObject({
      sanitized: 'BadName',
      validNameAccepted: true,
      traversalRejected: true,
      escapedAttribute: '&lt;img src=&quot;x&quot;&gt;',
      escapedJavascript: '"line\\n<script>"',
      resolvedModel: 'BAAI/bge-small-en-v1.5',
      modelContextWindow: 512,
      durationSeconds: 3723,
      extractedVideoId: 'vid00000002',
      ignoredIds: ['vid00000001', 'vid00000002'],
      ngramFastModeDisabled: false,
      ngramEnabled: true,
    });
  });

  it('tokenizes external and local sources with per-file, date, duration, live, ignore, and token limits', () => {
    expect(report.processor.replacementTokens).toEqual([
      'stupid', 'fucker', 'fucking', "fuck's",
    ]);
    expect(report.processor.chunking).toEqual(['one two three', 'four five']);
    expect(report.processor.filtered).toEqual({
      tokens: ['valid', 'omega', 'psi', 'chi'],
      filesProcessed: 1,
      videoIds: ['vid00000002'],
    });
    expect(report.processor.newestLimit.tokens).toEqual(['psi', 'chi']);
    expect(report.processor.firstLimit.tokens).toEqual(['valid', 'omega']);
    expect(report.processor.perVideoLimit.tokens).toEqual(['valid', 'omega', 'psi']);
    expect(report.processor.external.tokens).toEqual(['three', 'four']);
    expect(report.processor.external.videoIds).toEqual(['fixture-source']);
  });

  it('parses CLI options, enforces exclusive sources, and loads nested text directories by depth', () => {
    expect(report.cli.parsed).toMatchObject({
      source: 'txt-directory',
      depth: 1,
      centroidMode: 'word',
      centroidWords: 17,
      clusterMethod: 'leiden',
      clusterVariants: 3,
      focusText: 'Alpha',
      metricsCsv: true,
      fastMode: true,
      excludeLive: true,
      nicheWords: ['gaming', 'educational'],
    });
    expect(report.cli.mutuallyExclusiveSourcesRejected).toBe(true);
    expect(report.cli.externalDocuments).toEqual([
      { label: 'txt_root.txt', content: 'root document' },
      { label: 'txt_sub__one.txt', content: 'nested document' },
    ]);
    expect(report.cli.nicheMetricsRegistered).toEqual({
      gaming: true,
      educational: true,
    });
  });

  it('checks metric wiring and Burrows profiles, distances, ranks, representatives, and small-corpus fallbacks', () => {
    expect(report.analysis.metricWiringWarnings).toBe('');
    expect(report.analysis.burrowsProfile).toEqual({
      i: 0.5,
      and: 0.25,
    });
    expect(report.analysis.distance).toMatchObject({
      shape: [3, 3],
      diagonal: [0, 0, 0],
      symmetric: true,
    });
    expect(report.analysis.disagreementCount).toBe(3);
    expect(report.analysis.semanticCapitals).toEqual({
      world: 'Text B',
      byId: { '0': 'Text A', '1': 'Text C' },
    });
    expect(report.analysis.expandedDistance).toMatchObject({
      shape: [4, 4],
      symmetric: true,
      finite: true,
      zeroDiagonal: true,
    });
    expect(report.analysis.smallCorpusLayouts).toEqual({
      zero: [0, 2],
      one: [1, 2],
      two: [2, 2],
    });
    expect(report.analysis.distinctWordCount).toBe(3);
    expect(report.analysis.pipeline).toMatchObject({
      successfulTexts: ['Text A', 'Text B', 'Text C'],
      csvHeader: [
        'Text',
        'Closest 1',
        'Closest 1 Similarity',
        'Closest 2',
        'Closest 2 Similarity',
      ],
      nearestToA: 'Text B',
      metricsCsvRows: 4,
      similarityShape: [3, 3],
      burrowsSimilarityShape: [3, 3],
      visualization: {
        texts: ['Text A', 'Text B', 'Text C'],
        reducedShape: [3, 2],
        focusText: 'Text A',
        htmlPath: expect.stringMatching(/map\.html$/),
      },
    });
  });

  it('persists and merges metric cache entries, validates fingerprints, round-trips embeddings, and clears entries', () => {
    expect(report.cache).toMatchObject({
      mergedMetrics: { MATTR: 0.75, TTR: 0.5 },
      staleFingerprintRejected: true,
      invalidNameRejected: true,
      changedCorpusEmbeddingRejected: true,
      changedCorpusMetrics: { MATTR: 0.75 },
      cleared: true,
    });
    for (const embedding of [report.cache.memoryEmbedding, report.cache.diskEmbedding]) {
      expect(embedding[0]).toBeCloseTo(0.6, 5);
      expect(embedding[1]).toBeCloseTo(0.8, 5);
    }
  });

  it('converts WebVTT to VTX/TXT, skips existing output, and only removes verified source files', () => {
    expect(report.subtitles.vtxContent).toBe('Hello there\nWe are ready');
    expect(report.subtitles.vtxFirstRun).toEqual({
      converted: ['sample.vtt'],
      skipped: [],
      failed: ['broken.vtt'],
    });
    expect(report.subtitles.vtxSecondRun.skipped).toEqual(['sample.vtt']);
    expect(report.subtitles.txtContent).toBe('Hello there\nWe are ready');
    expect(report.subtitles.legacyEncoding).toBe('café');
    expect(report.subtitles.txtFailure).toEqual({
      converted: [],
      skipped: [],
      failed: ['broken.vtt'],
    });
    expect(report.subtitles.verifiedDelete).toEqual({
      deleted: 1,
      verifiedSourceRemains: false,
      unverifiedSourceRemains: true,
      missingVtxSourceRemains: true,
    });
    expect(report.subtitles.channelScan).toEqual(['alpha']);
  });

  it('covers downloader list normalization, handle filtering, URL construction, and safe finalization', () => {
    expect(report.downloader).toEqual({
      parsedHandles: ['alpha', 'BETA'],
      filteredChannels: ['Beta', 'Alpha'],
      channelUrlFromMetadata: 'https://www.youtube.com/channel/UC123',
      fallbackChannelUrl: 'https://www.youtube.com/@sample',
      normalizedIds: ['first', 'second'],
      formatDate: '2025-09-05',
      formatNumber: '12.3K',
      verifiedVttDeleted: true,
      unverifiedVttRemains: true,
      failedVttRemains: true,
    });
  });

  it('reports interpreter readiness without requiring a model download or touching project data', () => {
    expect(report.doctor.pythonChecks).toBe(2);
    expect(report.doctor.pythonStatus).toBe('ok');
    expect(report.doctor.reportIncludesFix).toBe(true);
  });
});
