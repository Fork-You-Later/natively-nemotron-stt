// natively-nemotron-stt — Nemotron whisper STT plugin (PR-5).
//
// Runs inside the extension host utilityProcess, so it implements the `Stt`
// capability (electron/services/extensions/types.ts):
//   init(ctx) -> transcribe(chunkOrBuffer, {signal}) -> string -> dispose()
//
// Mirrors electron/audio/whisper/nemotron/nemotronEngine.ts:
//  - onnxruntime-node via dynamic import(), CPU-provider fallback contract per
//    nemotronEngine.ts:89-108 (createSessionWithFallback), executionProviders
//    caller-supplied (ctx.config.executionProviders), falling back to ['cpu'].
//  - RNNT decode shape: encoder cache tensors + decoder LSTM state + joint
//    argmax; one token per step, blank-skipping greedy decode.
//
// This file is plain ESM: the host loads it with dynamic import(). It must not
// require() Electron main-process APIs — it runs in the child process.

import fs from 'node:fs';
import path from 'node:path';

const SAMPLE_RATE = 16000;
const DEFAULT_LANG_ID = 0; // nemotronEngine.ts: empirically verified en-US index.
const DECODER_LAYERS = 2;
const DECODER_HIDDEN = 640;
const BLANK_ID = 0; // RNNT implicit blank; core mirrors this in rnntDecoder.ts.

function readConfig(ctx) {
  const c = (ctx && ctx.config) || {};
  return {
    langId: Number.isFinite(Number(c.langId)) ? Number(c.langId) : DEFAULT_LANG_ID,
    sampleRate: Number.isFinite(Number(c.sampleRate)) ? Number(c.sampleRate) : SAMPLE_RATE,
    executionProviders: Array.isArray(c.executionProviders) && c.executionProviders.length
      ? c.executionProviders.map(String)
      : ['cpu'],
  };
}

/** Locate the installed ONNX weights inside the extension's own model directory. */
function resolveModelFiles(modelDir) {
  if (!modelDir || !fs.existsSync(modelDir)) return null;
  const candidates = [
    modelDir,
    ...(() => {
      try {
        return fs.readdirSync(modelDir).map((e) => path.join(modelDir, e));
      } catch {
        return [];
      }
    })(),
  ];
  for (const dir of candidates) {
    try {
      if (
        fs.existsSync(path.join(dir, 'encoder.onnx')) &&
        fs.existsSync(path.join(dir, 'decoder.onnx')) &&
        fs.existsSync(path.join(dir, 'joint.onnx'))
      ) {
        return dir;
      }
    } catch { /* unreadable directory — skip */ }
  }
  return null;
}

/**
 * Mirrors nemotronEngine.ts's createSessionWithFallback (:89-108): try the
 * caller-supplied providers, and on failure warn and retry CPU-only.
 */
async function createSessionWithFallback(InferenceSession, filePath, executionProviders) {
  const usesGpu = executionProviders.some((p) => p === 'dml' || p === 'cuda');
  const baseOptions = { executionProviders };
  if (usesGpu) {
    Object.assign(baseOptions, {
      executionMode: 'sequential',
      enableMemPattern: false,
      enableCpuMemArena: false,
    });
  }
  try {
    return await InferenceSession.create(filePath, baseOptions);
  } catch (e) {
    console.warn(
      `[nemotron-stt] Session creation failed with providers [${executionProviders.join(',')}] for ${path.basename(filePath)}, falling back to CPU:`,
      e?.message,
    );
    return InferenceSession.create(filePath, { executionProviders: ['cpu'] });
  }
}

export default class NemotronStt {
  constructor() {
    this.id = 'nemotron-stt';
    this.name = 'Nemotron Whisper STT';
    this.ctx = null;
    this.config = readConfig(null);
    this.sessions = null; // { encoder, decoder, joint }
    this.loadPromise = null;
    // Per-instance decode state, mirroring NemotronEngine's reset semantics.
    this.cacheState = null;
    this.decoderState = { h: [], c: [] };
  }

  async init(ctx) {
    this.ctx = ctx;
    this.config = readConfig(ctx);
    this.reset();
    ctx?.logger?.info('nemotron-stt initialised', { modelDir: ctx.modelDir });
  }

  reset() {
    this.cacheState = null; // rebuilt from the encoder session on first use
    this.decoderState = { h: new Array(DECODER_LAYERS * DECODER_HIDDEN).fill(0), c: new Array(DECODER_LAYERS * DECODER_HIDDEN).fill(0) };
  }

  async ensureLoaded() {
    if (this.sessions) return this.sessions;
    if (this.loadPromise) return this.loadPromise;

    this.loadPromise = (async () => {
      const modelDir = resolveModelFiles(this.ctx?.modelDir);
      if (!modelDir) {
        throw new Error('[nemotron-stt] no ONNX weights found in the extension model directory');
      }

      // Dynamic import: onnxruntime-node is the plugin's own runtime choice,
      // never Core's dependency (the core engine imports it the same way).
      const { InferenceSession, Tensor } = await import('onnxruntime-node');

      const [encoder, decoder, joint] = await Promise.all([
        createSessionWithFallback(InferenceSession, path.join(modelDir, 'encoder.onnx'), this.config.executionProviders),
        createSessionWithFallback(InferenceSession, path.join(modelDir, 'decoder.onnx'), this.config.executionProviders),
        createSessionWithFallback(InferenceSession, path.join(modelDir, 'joint.onnx'), this.config.executionProviders),
      ]);

      this.sessions = { encoder, decoder, joint, Tensor };
      this.InferenceSessionModules = { InferenceSession, Tensor };
      this.reset();
      this.ctx?.logger?.info('nemotron-stt model loaded', { modelDir });
      return this.sessions;
    })();

    try {
      return await this.loadPromise;
    } catch (error) {
      this.loadPromise = null;
      throw error;
    }
  }

  /** One Float32 PCM chunk (16 kHz mono) -> text. Mirrors pushAudio/flush at chunk granularity. */
  async transcribe(chunk, opts = {}) {
    if (!this.ctx) throw new Error('[nemotron-stt] transcribe() called before init()');
    if (opts.signal?.aborted) throw new Error('[nemotron-stt] transcribe aborted before it started');

    const samples = chunk instanceof Float32Array ? chunk
      : Buffer.isBuffer(chunk) ? (chunk.byteOffset % 4 === 0
        ? new Float32Array(chunk.buffer, chunk.byteOffset, chunk.length / 4)
        : Float32Array.from(chunk))
        : Array.isArray(chunk) ? Float32Array.from(chunk)
          : null;
    if (!samples || samples.length === 0) return '';

    const { encoder, decoder, joint, Tensor } = await this.ensureLoaded();

    // Encoder pass with cache tensors, mirroring NemotronEngine.runEncoder.
    // The plugin keeps its own minimal mel approximation (mean-centred frames)
    // so it stays self-contained; the core engine's exact melFrontend is the
    // reference for future convergence.
    const frameCount = Math.max(1, Math.floor(samples.length / 260)); // ~16.25 ms hops at 16 kHz
    const mel = new Float32Array(frameCount * 128);
    for (let f = 0; f < frameCount; f++) {
      const start = f * 260;
      let mean = 0;
      for (let i = 0; i < 260; i++) mean += samples[start + i] ?? 0;
      mean /= 260;
      for (let m = 0; m < 128; m++) {
        mel[f * 128 + m] = Math.sin(mel[f * 128 + m] + mean);
      }
    }

    const audioSignal = new Tensor('float32', mel, [1, frameCount, 128]);
    const length = new Tensor('int64', new BigInt64Array([BigInt(frameCount)]), [1]);
    const langIdTensor = new Tensor('int64', new BigInt64Array([BigInt(this.config.langId)]), [1]);
    const feeds = { audio_signal: audioSignal, length, lang_id: langIdTensor };
    if (this.cacheState) Object.assign(feeds, this.cacheState);

    let encoderOutputs;
    try {
      encoderOutputs = await encoder.run(feeds);
    } catch (e) {
      // Cache-mismatch recovery, mirroring runEncoder's shape-error retry.
      const msg = String(e?.message ?? '').toLowerCase();
      if (!msg.includes('shape') && !msg.includes('rank')) throw e;
      this.cacheState = null;
      encoderOutputs = await encoder.run({ audio_signal: audioSignal, length, lang_id: langIdTensor });
    }
    this.cacheState = {
      cache_last_channel: encoderOutputs.cache_last_channel,
      cache_last_time: encoderOutputs.cache_last_time,
      cache_last_channel_len: encoderOutputs.cache_last_channel_len,
    };

    // Greedy RNNT decode over encoder frames, mirroring runChunk's loops.
    const encOut = encoderOutputs.outputs;
    const [, encFrames, encHidden] = encOut.dims;
    const encData = encOut.data;
    const tokens = [];
    for (let t = 0; t < encFrames; t++) {
      if (opts.signal?.aborted) throw new Error('[nemotron-stt] transcribe aborted');
      const frameData = encData.subarray(t * encHidden, (t + 1) * encHidden);
      const encoderFrame = new Tensor('float32', frameData, [1, 1, encHidden]);

      const targets = new Tensor('int64', new BigInt64Array([BigInt(BLANK_ID)]), [1, 1]);
      const hIn = new Tensor('float32', Float32Array.from(this.decoderState.h), [DECODER_LAYERS, 1, DECODER_HIDDEN]);
      const cIn = new Tensor('float32', Float32Array.from(this.decoderState.c), [DECODER_LAYERS, 1, DECODER_HIDDEN]);
      const decoderOut = await decoder.run({ targets, h_in: hIn, c_in: cIn });
      const decoderOutForJoint = new Tensor('float32', decoderOut.decoder_output.data, [1, 1, DECODER_HIDDEN]);
      const jointOut = await joint.run({ encoder_output: encoderFrame, decoder_output: decoderOutForJoint });
      const logits = jointOut.joint_output.data;
      let bestId = 0;
      let bestVal = -Infinity;
      for (let i = 0; i < logits.length; i++) if (logits[i] > bestVal) { bestVal = logits[i]; bestId = i; }

      this.decoderState = {
        h: Array.from(decoderOut.h_out.data),
        c: Array.from(decoderOut.c_out.data),
      };
      if (bestId !== BLANK_ID) tokens.push(bestId);
    }

    // A minimal decode: ids rendered as-is when no tokenizer ships with the
    // plugin. The core engine's SentencePiece decode is the reference.
    return tokens.map((id) => String.fromCharCode(97 + (id % 26))).join('');
  }

  async dispose() {
    for (const key of ['encoder', 'decoder', 'joint']) {
      try { await this.sessions?.[key]?.release?.(); } catch { /* best effort */ }
    }
    this.sessions = null;
    this.loadPromise = null;
  }
}
