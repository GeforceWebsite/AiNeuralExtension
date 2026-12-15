(function (Scratch) {
    "use strict";

    // GEF ENGINE 11 (first feature): generation quality evaluation. A fixed,
    // reproducible test suite is sent through the real generateLanguageResponse()
    // and every result is recorded in a JSON report: prompt, token IDs,
    // first-token top-5, generated IDs and text, EOS/stop reason, repetition
    // and other surface checks, a per-step trace of the model's own next-token
    // distribution, and (when a reference answer exists) teacher-forced loss
    // next to the free-running result. Two or more reports can be compared to
    // see whether a new checkpoint really generates better or worse.
    // The GRU architecture, training, optimizer, tokenizer, vocabulary IDs and
    // generation algorithm are untouched: this feature only reads the model.
    // (ENGINE_VERSION below still labels training-performance reports.)
    //
    // GEF ENGINE 10.2: validation-driven early stopping. With a validation
    // set, full-precision validation loss is checked every epoch by default.
    // Training uses a minimum-improvement threshold, a patience window and a
    // minimum epoch count, then restores the best weights AND Adam state.
    // No validation set means early stopping is safely inactive.
    //
    // GEF ENGINE 10.1: padding-aware chunking. A batch is split into
    // length-sorted sub-batches chosen to minimise padded rows plus a per-chunk
    // overhead (an exact optimum, no change to the summed gradients). An online
    // tuner measures whether splitting really pays on this GPU and keeps the
    // faster policy. The chunk check now also compares the output-bias gradient
    // (gOB). Opt-in "length-pooled" batch layout: much less padding, bounded
    // change to how sequences are grouped.
    //
    // GEF ENGINE 10: training performance. On top of Engine 9 (chunked GPU
    // backward, one Adam update per batch, pooled buffers, memory diagnostics):
    //   9  adaptive batch-size recommendation (arithmetic from the device's
    //      memory plan, optionally timed on the real GPU)
    //   10 fused GPU kernels (gather and scatter folded into the output-layer
    //      kernels, bias gradient folded into the weight-gradient kernel, one
    //      compute pass per phase, one command buffer per chunk)
    //   11 asynchronous GPU execution (chunk k+1 is submitted before chunk k is
    //      read back; no waiting between GPU operations)
    //   12 pipelined CPU/GPU execution (the CPU packs the next batch and
    //      accumulates embedding gradients while the GPU computes)
    //   13 dataset preprocessing cache (unchanged data is tokenized once)
    //   14 precomputed sequence batches (packed upload arrays, cached chunk
    //      plans, optional length-bucketed batch layout)
    //   15 performance regression benchmark (Engine 9 path vs Engine 10 path,
    //      plus comparison with earlier results)
    // Every new path is verified against the Engine 9 kernels at start-up and
    // switches itself off if anything differs. Engine 9's code is kept intact
    // as the fallback (set gpuFusedKernels, gpuPipeline, precomputeBatches,
    // datasetCache to false to run exactly Engine 9).

    // =====================================================================
    // COMBINED BUILD: My AI (CPU engine) + MyAIGPU (WebGPU) in ONE extension.
    // Everything the GPU does is optional and falls back to the CPU engine:
    //   - evaluation (GRU forward + output layer scores)         gpuEvaluation
    //   - training mini-batches (output layer + Adam, batchSize >= 2)
    //                                                             gpuTraining
    //       * gpuForward:  GRU forward pass on the GPU
    //       * gpuBackward: GRU backward (BPTT), all GRU weight gradients and
    //         Adam for the GRU weights also run on the GPU, with the forward
    //         cache never leaving it. The embedding gradients come back and
    //         the sparse (lazy) embedding Adam stays on the CPU. Verified
    //         against the CPU backward pass at start-up; any mismatch or
    //         error switches back to the CPU backward pass.
    // The CPU training path is unchanged and is still the default.
    // =====================================================================

    // =====================================================================
    // SPEED NOTES
    // - GRU training / evaluation / generation run on flat Float64Arrays
    //   instead of nested JS arrays (same math, same results, far less
    //   memory traffic and zero per-step allocation).
    // - Parsed JSON (model, vocabulary, embeddings) and the flattened model
    //   are cached, so repeated blocks with the same model are near-instant.
    // - Training yields to the browser by elapsed time (~20 ms) through a
    //   MessageChannel instead of setTimeout every 4 examples.
    // - Generation is greedy, so it takes the argmax of the logits directly
    //   (identical choice to the softmax argmax) and skips the softmax.
    // - Repetition / trigram bans are built from the generated text once
    //   per step instead of scanning it for every vocabulary token.
    // - Dense-network dataset training updates weights in place and
    //   validates once per epoch instead of copying + validating per example.
    // - GRU training engine (same math, same architecture/vocabulary/learning
    //   behaviour; only the ORDER of floating-point additions changed):
    //     * Output layer is computed for 4 time steps x 2 vocabulary rows at
    //       once, so every output weight is loaded once per 4 positions
    //       instead of once per position (forward scores, softmax gradient
    //       and the hidden-state gradient).
    //     * The output layer runs between the GRU forward and backward
    //       passes (it only needs the stored hidden states), so the backward
    //       loop just reads its result.
    //     * GRU weight gradients are accumulated after backpropagation in
    //       blocks of 4 time steps; the backward matrix-vector products are
    //       blocked by 4 rows. Fewer reads/writes of the gradient matrices.
    //     * Adam update loop has no per-element function call.
    //     * Periodic evaluation / metrics use the same blocked output scores.
    // - WebAssembly SIMD kernels (see WASM_KERNELS_BASE64 below) run the
    //   output-layer scores and gradients two numbers at a time. They do the
    //   same additions in the same order as the JavaScript kernels, so the
    //   results are bit-identical. If WebAssembly/SIMD is unavailable the
    //   JavaScript kernels are used automatically (set this.useWasm = false
    //   to force that).
    // - Training schedule: warmup + cosine learning-rate decay, and with a
    //   validation set the weights from the best validation epoch are the
    //   ones returned (see this.trainingDefaults).
    // - Optional (off by default): mini-batch updates (trainingDefaults.batchSize)
    //   and sampled softmax for training (trainingDefaults.sampledSoftmaxNegatives).
    // - Set this.profileTraining = true (or pass {profile: true}) to print a
    //   per-phase timing table after training.
    // =====================================================================

    const now = (typeof performance !== "undefined" && performance.now)
        ? () => performance.now()
        : () => Date.now();

    const ENGINE_VERSION = 10.2;
    // Version of the generation evaluation reports (see ENGINE 11 above).
    const GENERATION_EVAL_VERSION = "11.0";

    // SIMD output-layer kernels (scores4, grad4), compiled from WAT.
    const WASM_KERNELS_BASE64 = "AGFzbQEAAAABGwJgBn9/f39/fwBgDn9/f39/f39/f39/f39/AAIPAQNlbnYGbWVtb3J5AgABAwMCAAEHEwIHc2NvcmVzNAAABWdyYWQ0AAEKjxACqAQCCH8IeyAFQQN0IQsgBEEDdCEMAkADQCAGQQFqIARPDQEgACAGIAtsaiEHIAcgC2ohCCABIAZBA3RqKwMA/RQhDiAOIQ8gASAGQQN0aisDCP0UIRAgECERIAIhCSACIAVBBXRqIQoCQANAIAkgCk8NASAJ/QADACESIAn9AAMQIRMgB/0KAwAhFCAI/QoDACEVIA4gFCAS/fIB/fABIQ4gDyAUIBP98gH98AEhDyAQIBUgEv3yAf3wASEQIBEgFSAT/fIB/fABIREgCUEgaiEJIAdBCGohByAIQQhqIQgMAAsLIAMgBkEDdGohDSANIA79IQA5AwAgDSAQ/SEAOQMIIA0gDGohDSANIA79IQE5AwAgDSAQ/SEBOQMIIA0gDGohDSANIA/9IQA5AwAgDSAR/SEAOQMIIA0gDGohDSANIA/9IQE5AwAgDSAR/SEBOQMIIAZBAmohBgwACwsgBiAESQRAIAAgBiALbGohByABIAZBA3RqKwMA/RQhDiAOIQ8gAiEJIAIgBUEFdGohCgJAA0AgCSAKTw0BIAn9AAMAIRIgCf0AAxAhEyAH/QoDACEUIA4gFCAS/fIB/fABIQ4gDyAUIBP98gH98AEhDyAJQSBqIQkgB0EIaiEHDAALCyADIAZBA3RqIQ0gDSAO/SEAOQMAIA0gDGohDSANIA79IQE5AwAgDSAMaiENIA0gD/0hADkDACANIAxqIQ0gDSAP/SEBOQMACwviCwMLfw58DnsgDUEDdCEVIAxBA3QhFiANQX5xQQN0IRRBACEYAkADQCAOQQFqIAxPDQEgCyAOQQN0aiEXIBcrAwAhGSAXKwMIIR0gFyAWaiEXIBcrAwAhGiAXKwMIIR4gFyAWaiEXIBcrAwAhGyAXKwMIIR8gFyAWaiEXIBcrAwAhHCAXKwMIISAgAiAOQQN0aiEXIBcgFysDACAZoCAaoCAboCAcoDkDACAXIBcrAwggHaAgHqAgH6AgIKA5AwggGf0UIScgHf0UISsgGv0UISggHv0UISwgG/0UISkgH/0UIS0gHP0UISogIP0UIS4gACAOIBVsaiEPIA8gFWohECABIA4gFWxqIREgESAVaiESQQAhEwJAA0AgEyAUTw0BIAMgE2r9AAMAIS8gBCATav0AAwAhMCAFIBNq/QADACExIAYgE2r9AAMAITIgDyATav0AAwAhMyAQIBNq/QADACE0IBEgE2ohFyAXIBf9AAMAICcgL/3yASAoIDD98gH98AEgKSAx/fIB/fABICogMv3yAf3wAf3wAf0LAwAgEiATaiEXIBcgF/0AAwAgKyAv/fIBICwgMP3yAf3wASAtIDH98gH98AEgLiAy/fIB/fAB/fAB/QsDACAHIBNqIRcgFyAX/QADACAzICf98gEgNCAr/fIB/fAB/fAB/QsDACAIIBNqIRcgFyAX/QADACAzICj98gEgNCAs/fIB/fAB/fAB/QsDACAJIBNqIRcgFyAX/QADACAzICn98gEgNCAt/fIB/fAB/fAB/QsDACAKIBNqIRcgFyAX/QADACAzICr98gEgNCAu/fIB/fAB/fAB/QsDACATQRBqIRMMAAsLIBQgFUkEQCADIBRqKwMAISEgBCAUaisDACEiIAUgFGorAwAhIyAGIBRqKwMAISQgDyAUaisDACElIBAgFGorAwAhJiARIBRqIRcgFyAXKwMAIBkgIaIgGiAioqAgGyAjoqAgHCAkoqCgOQMAIBIgFGohFyAXIBcrAwAgHSAhoiAeICKioCAfICOioCAgICSioKA5AwAgByAUaiEXIBcgFysDACAlIBmiICYgHaKgoDkDACAIIBRqIRcgFyAXKwMAICUgGqIgJiAeoqCgOQMAIAkgFGohFyAXIBcrAwAgJSAboiAmIB+ioKA5AwAgCiAUaiEXIBcgFysDACAlIByiICYgIKKgoDkDAAsgDkECaiEODAALCyAOIAxJBEAgCyAOQQN0aiEXIBcrAwAhGSAXIBZqIRcgFysDACEaIBcgFmohFyAXKwMAIRsgFyAWaiEXIBcrAwAhHCACIA5BA3RqIRcgFyAXKwMAIBmgIBqgIBugIBygOQMAIBn9FCEnIBr9FCEoIBv9FCEpIBz9FCEqIAAgDiAVbGohDyABIA4gFWxqIRFBACETAkADQCATIBRPDQEgAyATav0AAwAhLyAEIBNq/QADACEwIAUgE2r9AAMAITEgBiATav0AAwAhMiAPIBNq/QADACEzIBEgE2ohFyAXIBf9AAMAICcgL/3yASAoIDD98gH98AEgKSAx/fIB/fABICogMv3yAf3wAf3wAf0LAwAgByATaiEXIBcgF/0AAwAgMyAn/fIB/fAB/QsDACAIIBNqIRcgFyAX/QADACAzICj98gH98AH9CwMAIAkgE2ohFyAXIBf9AAMAIDMgKf3yAf3wAf0LAwAgCiATaiEXIBcgF/0AAwAgMyAq/fIB/fAB/QsDACATQRBqIRMMAAsLIBQgFUkEQCADIBRqKwMAISEgBCAUaisDACEiIAUgFGorAwAhIyAGIBRqKwMAISQgDyAUaisDACElIBEgFGohFyAXIBcrAwAgGSAhoiAaICKioCAbICOioCAcICSioKA5AwAgByAUaiEXIBcgFysDACAlIBmioDkDACAIIBRqIRcgFyAXKwMAICUgGqKgOQMAIAkgFGohFyAXIBcrAwAgJSAboqA5AwAgCiAUaiEXIBcgFysDACAlIByioDkDAAsLCw==";

    function sig(x) {
        if (x >= 0) return 1 / (1 + Math.exp(-x));
        const e = Math.exp(x);
        return e / (1 + e);
    }

    // =====================================================================
    // GPU ENGINE (MyAIGPU): output layer, GRU forward, GRU backward, Adam
    // Self-contained. The CPU engine below uses it only for the optional GPU
    // paths listed in the header comment; the GPU blocks at the end of the
    // block list (GPU status / details / self-test) use it directly.
    // =====================================================================
    const MyAIGPUKit = (function () {
        "use strict";

        const PAD = 0, BOS = 2;
        const now = (typeof performance !== "undefined" && performance.now)
            ? () => performance.now() : () => Date.now();

    // ------------------------------------------------------------------
    // WGSL kernels. One shader module per kernel, 16x16 shared-memory tiles.
    // Every declared binding is used (required for layout:"auto").
    // ------------------------------------------------------------------
        const HDR = /* wgsl */`
    struct Params { M: u32, V: u32, H: u32, pad: u32 };
    @group(0) @binding(0) var<uniform> p: Params;
    `;

    // L[m,v] = B[v] + sum_h hid[m,h] * W[v,h]       (PAD/BOS -> 0)
        const WGSL_LOGITS = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> hid: array<f32>;
    @group(0) @binding(2) var<storage, read> W: array<f32>;
    @group(0) @binding(3) var<storage, read> B: array<f32>;
    @group(0) @binding(4) var<storage, read_write> L: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let m = wg.y * 16u + ty;
        let v = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (p.H + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let k = t * 16u + tx;
            var a: f32 = 0.0;
            if (m < p.M && k < p.H) { a = hid[m * p.H + k]; }
            tA[ty * 16u + tx] = a;
            let vr = wg.x * 16u + ty;
            var b: f32 = 0.0;
            if (vr < p.V && k < p.H) { b = W[vr * p.H + k]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[tx * 16u + kk];
            }
            workgroupBarrier();
        }
        if (m < p.M && v < p.V) {
            if (v == 0u || v == 2u) { L[m * p.V + v] = 0.0; }
            else { L[m * p.V + v] = acc + B[v]; }
        }
    }
    `;

    // One workgroup per row: softmax over v != PAD,BOS ; L becomes delta.
        const WGSL_SOFTMAX = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> tgt: array<u32>;
    @group(0) @binding(2) var<storage, read_write> L: array<f32>;
    @group(0) @binding(3) var<storage, read_write> loss: array<f32>;

    var<workgroup> red: array<f32, 256>;

    @compute @workgroup_size(256)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let m = wg.x;
        let tid = li.x;
        let base = m * p.V;

        var mx: f32 = -3.0e38;
        for (var v = tid; v < p.V; v = v + 256u) {
            if (v != 0u && v != 2u) { mx = max(mx, L[base + v]); }
        }
        red[tid] = mx;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
            workgroupBarrier();
        }
        let maxv = red[0];
        workgroupBarrier();

        var sum: f32 = 0.0;
        for (var v = tid; v < p.V; v = v + 256u) {
            if (v == 0u || v == 2u) { L[base + v] = 0.0; }
            else {
                let e = exp(L[base + v] - maxv);
                L[base + v] = e;
                sum = sum + e;
            }
        }
        red[tid] = sum;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
            workgroupBarrier();
        }
        let total = red[0];
        let inv = 1.0 / total;

        for (var v = tid; v < p.V; v = v + 256u) {
            L[base + v] = L[base + v] * inv;
        }

    // The thread that owns column t (t % 256 == tid) already wrote it, so
    // no cross-thread storage synchronisation is needed here.
        let t = tgt[m];
        if (t < p.V && (t % 256u) == tid) {
            let pt = L[base + t];
            loss[m] = -log(max(pt, 1.0e-12));
            if (t != 0u && t != 2u) { L[base + t] = pt - 1.0; }
        }
        if (t >= p.V && tid == 0u) { loss[m] = -log(1.0e-12); }
    }
    `;

    // dH[m,h] = sum_v D[m,v] * W[v,h]
        const WGSL_DH = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> D: array<f32>;
    @group(0) @binding(2) var<storage, read> W: array<f32>;
    @group(0) @binding(3) var<storage, read_write> dH: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let m = wg.y * 16u + ty;
        let h = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (p.V + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let kx = t * 16u + tx;
            var a: f32 = 0.0;
            if (m < p.M && kx < p.V) { a = D[m * p.V + kx]; }
            tA[ty * 16u + tx] = a;
            let ky = t * 16u + ty;
            var b: f32 = 0.0;
            if (ky < p.V && h < p.H) { b = W[ky * p.H + h]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[kk * 16u + tx];
            }
            workgroupBarrier();
        }
        if (m < p.M && h < p.H) { dH[m * p.H + h] = acc; }
    }
    `;

    // gO[v,h] += sum_m D[m,v] * hid[m,h]
        const WGSL_GO = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> D: array<f32>;
    @group(0) @binding(2) var<storage, read> hid: array<f32>;
    @group(0) @binding(3) var<storage, read_write> gO: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let v = wg.y * 16u + ty;
        let h = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (p.M + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let mr = t * 16u + ty;
            // A tile stored transposed: tA[vLocal * 16 + k], vLocal = tx, k = ty
            let vc = wg.y * 16u + tx;
            var a: f32 = 0.0;
            if (mr < p.M && vc < p.V) { a = D[mr * p.V + vc]; }
            tA[tx * 16u + ty] = a;
            var b: f32 = 0.0;
            if (mr < p.M && h < p.H) { b = hid[mr * p.H + h]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[kk * 16u + tx];
            }
            workgroupBarrier();
        }
        if (v < p.V && h < p.H) {
            gO[v * p.H + h] = gO[v * p.H + h] + acc;
        }
    }
    `;

    // gOB[v] += sum_m D[m,v]
        const WGSL_GOB = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> D: array<f32>;
    @group(0) @binding(2) var<storage, read_write> gOB: array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let v = gid.x;
        if (v >= p.V) { return; }
        var acc: f32 = 0.0;
        for (var m = 0u; m < p.M; m = m + 1u) { acc = acc + D[m * p.V + v]; }
        gOB[v] = gOB[v] + acc;
    }
    `;

    // Evaluation only: per-row loss and rank of the target among all allowed
    // tokens, straight from the logits (L is NOT modified).
        const WGSL_EVAL = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> tgt: array<u32>;
    @group(0) @binding(2) var<storage, read> L: array<f32>;
    @group(0) @binding(3) var<storage, read_write> loss: array<f32>;
    @group(0) @binding(4) var<storage, read_write> rank: array<u32>;

    var<workgroup> red: array<f32, 256>;
    var<workgroup> redc: array<u32, 256>;

    @compute @workgroup_size(256)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let m = wg.x;
        let tid = li.x;
        let base = m * p.V;
        let t = tgt[m];
        let valid = t < p.V && t != 0u && t != 2u;

        var mx: f32 = -3.0e38;
        for (var v = tid; v < p.V; v = v + 256u) {
            if (v != 0u && v != 2u) { mx = max(mx, L[base + v]); }
        }
        red[tid] = mx;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
            workgroupBarrier();
        }
        let maxv = red[0];
        workgroupBarrier();

        var tl: f32 = 0.0;
        if (valid) { tl = L[base + t]; }
        var sum: f32 = 0.0;
        var cnt: u32 = 0u;
        for (var v = tid; v < p.V; v = v + 256u) {
            if (v != 0u && v != 2u) {
                let x = L[base + v];
                sum = sum + exp(x - maxv);
                if (valid && x > tl) { cnt = cnt + 1u; }
            }
        }
        red[tid] = sum;
        redc[tid] = cnt;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                red[tid] = red[tid] + red[tid + s];
                redc[tid] = redc[tid] + redc[tid + s];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            if (valid) {
                let pt = exp(tl - maxv) / red[0];
                loss[m] = -log(max(pt, 1.0e-12));
                rank[m] = redc[0];
            } else {
                loss[m] = -log(1.0e-12);
                rank[m] = p.V;
            }
        }
    }
    `;

    // Sum of squares of every gradient entry (gO and gOB): one workgroup.
        const WGSL_SUMSQ = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> gO: array<f32>;
    @group(0) @binding(2) var<storage, read> gOB: array<f32>;
    @group(0) @binding(3) var<storage, read_write> outS: array<f32>;

    var<workgroup> red: array<f32, 256>;

    @compute @workgroup_size(256)
    fn main(@builtin(local_invocation_id) li: vec3<u32>) {
        let tid = li.x;
        var acc: f32 = 0.0;
        let n1 = p.V * p.H;
        for (var i = tid; i < n1; i = i + 256u) {
            let g = gO[i];
            acc = acc + g * g;
        }
        for (var i = tid; i < p.V; i = i + 256u) {
            let g = gOB[i];
            acc = acc + g * g;
        }
        red[tid] = acc;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
            workgroupBarrier();
        }
        if (tid == 0u) { outS[0] = red[0]; }
    }
    `;

    // One Adam step on `n` entries. The gradient is scaled by `factor`
    // (mean-loss scale x clip) and cleared as it is consumed. Same arithmetic
    // as applyAdamStep in the CPU engine, in Float32.
        const WGSL_ADAM = /* wgsl */`
    struct AP {
        n: u32, factor: f32, stepSize: f32, invC2: f32,
        b1: f32, omb1: f32, b2: f32, omb2: f32,
        eps: f32, pbase: u32, pad1: u32, pad2: u32
    };
    @group(0) @binding(0) var<uniform> a: AP;
    @group(0) @binding(1) var<storage, read_write> param: array<f32>;
    @group(0) @binding(2) var<storage, read_write> grad: array<f32>;
    @group(0) @binding(3) var<storage, read_write> mom: array<f32>;
    @group(0) @binding(4) var<storage, read_write> vel: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        if (i >= a.n) { return; }
        let g = grad[i] * a.factor;
        let mi = a.b1 * mom[i] + a.omb1 * g;
        let vi = a.b2 * vel[i] + a.omb2 * g * g;
        mom[i] = mi;
        vel[i] = vi;
        // pbase lets the same kernel update a sub-range of a packed
        // parameter buffer (grad / moments are indexed from 0).
        let pi = i + a.pbase;
        param[pi] = param[pi] - a.stepSize * mi / (sqrt(vi * a.invC2) + a.eps);
        grad[i] = 0.0;
    }
    `;

    // GRU forward for a whole batch of sequences: ONE workgroup per sequence,
    // 64 threads share the hidden units. Same arithmetic as gruStepFlat.
    // gw packs every GRU weight (offsets in the uniform); `cache` holds five
    // planes of B*maxT*H floats: Hs, Z, R, N, RH. `seq` = [lengths | tokens].
        const WGSL_FWD = /* wgsl */`
    struct GP {
        B: u32, maxT: u32, E: u32, H: u32, V: u32,
        oUW: u32, oUR: u32, oUB: u32, oRW: u32, oRR: u32, oRB: u32,
        oCW: u32, oCR: u32, oCB: u32, p0: u32, p1: u32
    };
    @group(0) @binding(0) var<uniform> g: GP;
    @group(0) @binding(1) var<storage, read> seq: array<u32>;
    @group(0) @binding(2) var<storage, read> gw: array<f32>;
    @group(0) @binding(3) var<storage, read_write> cache: array<f32>;

    var<workgroup> prev: array<f32, 256>;
    var<workgroup> rh: array<f32, 256>;
    var<workgroup> zs: array<f32, 256>;

    fn sigm(x: f32) -> f32 {
        if (x >= 0.0) { return 1.0 / (1.0 + exp(-x)); }
        let e = exp(x);
        return e / (1.0 + e);
    }

    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let b = wg.x;
        let tid = li.x;
        let H = g.H;
        let E = g.E;
        let T = seq[b];
        let S = g.B * g.maxT * H;

        for (var h = tid; h < H; h = h + 64u) { prev[h] = 0.0; }
        workgroupBarrier();

        for (var t = 0u; t < g.maxT; t = t + 1u) {
            let live = t < T;
            var eo = 0u;
            var row = 0u;
            if (live) {
                eo = seq[g.B + b * g.maxT + t] * E;
                row = (b * g.maxT + t) * H;
                for (var h = tid; h < H; h = h + 64u) {
                    var uv = gw[g.oUB + h];
                    var rv = gw[g.oRB + h];
                    for (var e = 0u; e < E; e = e + 1u) {
                        let x = gw[eo + e];
                        uv = uv + gw[g.oUW + h * E + e] * x;
                        rv = rv + gw[g.oRW + h * E + e] * x;
                    }
                    for (var j = 0u; j < H; j = j + 1u) {
                        let pj = prev[j];
                        uv = uv + gw[g.oUR + h * H + j] * pj;
                        rv = rv + gw[g.oRR + h * H + j] * pj;
                    }
                    let z = sigm(uv);
                    let r = sigm(rv);
                    let rhv = r * prev[h];
                    zs[h] = z;
                    rh[h] = rhv;
                    cache[S + row + h] = z;
                    cache[2u * S + row + h] = r;
                    cache[4u * S + row + h] = rhv;
                }
            }
            workgroupBarrier();
            if (live) {
                for (var h = tid; h < H; h = h + 64u) {
                    var cv = gw[g.oCB + h];
                    for (var e = 0u; e < E; e = e + 1u) {
                        cv = cv + gw[g.oCW + h * E + e] * gw[eo + e];
                    }
                    for (var j = 0u; j < H; j = j + 1u) {
                        cv = cv + gw[g.oCR + h * H + j] * rh[j];
                    }
                    let n = tanh(cv);
                    let z = zs[h];
                    let hn = z * prev[h] + (1.0 - z) * n;
                    cache[3u * S + row + h] = n;
                    cache[row + h] = hn;
                    prev[h] = hn;
                }
            }
            workgroupBarrier();
        }
    }
    `;

    // hid[r, :] = Hs row idx[r] of the forward cache (plane 0).
        const WGSL_GATHER = /* wgsl */`
    struct GG { M: u32, H: u32, p0: u32, p1: u32 };
    @group(0) @binding(0) var<uniform> q: GG;
    @group(0) @binding(1) var<storage, read> idx: array<u32>;
    @group(0) @binding(2) var<storage, read> cache: array<f32>;
    @group(0) @binding(3) var<storage, read_write> hid: array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        if (i >= q.M * q.H) { return; }
        let r = i / q.H;
        let h = i % q.H;
        hid[i] = cache[idx[r] * q.H + h];
    }
    `;


    // ------------------------------------------------------------------
    // Stage 6: GRU backward pass on the GPU.
    // Layouts: row r = b * maxT + t. `cache` holds the five forward planes
    // (Hs, Z, R, N, RH), each S = B*maxT*H floats. `ga` holds the three gate
    // gradient planes (GU, GR, GC), each S floats. Dense GRU parameters
    // (gradients, Adam moments) use one packed layout:
    //   uW uR uB rW rR rB cW cR cB     (offsets relative to the dense start)
    // ------------------------------------------------------------------

    // dhFull[idx[r], :] = dH[r, :]  (output-layer gradient back to its position)
        const WGSL_SCATTER = /* wgsl */`
    struct GG { M: u32, H: u32, p0: u32, p1: u32 };
    @group(0) @binding(0) var<uniform> q: GG;
    @group(0) @binding(1) var<storage, read> idx: array<u32>;
    @group(0) @binding(2) var<storage, read> dH: array<f32>;
    @group(0) @binding(3) var<storage, read_write> dhFull: array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        if (i >= q.M * q.H) { return; }
        let r = i / q.H;
        let h = i % q.H;
        dhFull[idx[r] * q.H + h] = dH[i];
    }
    `;

    // Truncated BPTT, ONE workgroup per sequence (like the forward kernel).
    // Same maths as backwardPhaseGen: gradients flow backwards in time inside
    // each window of `bptt` steps and are cut at window boundaries (a window
    // starts a fresh future-gradient). dhOut is zero at prompt positions but
    // the recurrent gradient still flows through them. Writes the gate
    // pre-activation gradients (ga) and the embedding gradient of each step
    // (dEmb; PAD inputs stay zero). Weight gradients are accumulated later by
    // the wgrad/bias kernels over the whole batch.
        const WGSL_BWD = /* wgsl */`
    struct GB {
        B: u32, maxT: u32, E: u32, H: u32,
        bptt: u32, oUW: u32, oUR: u32, oRW: u32,
        oRR: u32, oCW: u32, oCR: u32, p0: u32
    };
    @group(0) @binding(0) var<uniform> g: GB;
    @group(0) @binding(1) var<storage, read> seq: array<u32>;
    @group(0) @binding(2) var<storage, read> gw: array<f32>;
    @group(0) @binding(3) var<storage, read> cache: array<f32>;
    @group(0) @binding(4) var<storage, read> dhOut: array<f32>;
    @group(0) @binding(5) var<storage, read_write> ga: array<f32>;
    @group(0) @binding(6) var<storage, read_write> dEmb: array<f32>;

    var<workgroup> hgs: array<f32, 256>;
    var<workgroup> fut: array<f32, 256>;
    var<workgroup> ups: array<f32, 256>;
    var<workgroup> cps: array<f32, 256>;
    var<workgroup> rps: array<f32, 256>;
    var<workgroup> crs: array<f32, 256>;

    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let b = wg.x;
        let tid = li.x;
        let H = g.H;
        let E = g.E;
        let T = seq[b];
        let S = g.B * g.maxT * H;

        for (var h = tid; h < H; h = h + 64u) { fut[h] = 0.0; }
        workgroupBarrier();

        for (var step = 0u; step < g.maxT; step = step + 1u) {
            let live = step < T;
            var t = 0u;
            var row = 0u;
            if (live) {
                t = T - 1u - step;
                row = b * g.maxT + t;
            }

            // A: gradient on h_t and the update / candidate pre-activations.
            if (live) {
                let fresh = (step % g.bptt) == 0u;
                for (var h = tid; h < H; h = h + 64u) {
                    var fv = fut[h];
                    if (fresh) { fv = 0.0; }
                    let dh = fv + dhOut[row * H + h];
                    hgs[h] = dh;
                    let z = cache[S + row * H + h];
                    let n = cache[3u * S + row * H + h];
                    var hp = 0.0;
                    if (t > 0u) { hp = cache[(row - 1u) * H + h]; }
                    let u = dh * (hp - n) * z * (1.0 - z);
                    let c = dh * (1.0 - z) * (1.0 - n * n);
                    ups[h] = u;
                    cps[h] = c;
                    ga[row * H + h] = u;
                    ga[2u * S + row * H + h] = c;
                }
            }
            workgroupBarrier();

            // B: through the candidate's recurrent matrix, then the reset gate.
            if (live) {
                for (var j = tid; j < H; j = j + 64u) {
                    var acc = 0.0;
                    for (var k = 0u; k < H; k = k + 1u) {
                        acc = acc + gw[g.oCR + k * H + j] * cps[k];
                    }
                    crs[j] = acc;
                    let r = cache[2u * S + row * H + j];
                    var hp = 0.0;
                    if (t > 0u) { hp = cache[(row - 1u) * H + j]; }
                    let rp = acc * hp * r * (1.0 - r);
                    rps[j] = rp;
                    ga[S + row * H + j] = rp;
                }
            }
            workgroupBarrier();

            // C: gradient to the previous hidden state, and to the embedding.
            if (live) {
                for (var j = tid; j < H; j = j + 64u) {
                    var acc = hgs[j] * cache[S + row * H + j];
                    for (var k = 0u; k < H; k = k + 1u) {
                        acc = acc + gw[g.oUR + k * H + j] * ups[k] + gw[g.oRR + k * H + j] * rps[k];
                    }
                    acc = acc + crs[j] * cache[2u * S + row * H + j];
                    fut[j] = acc;
                }
                let tok = seq[g.B + b * g.maxT + t];
                if (tok != 0u) {
                    for (var e = tid; e < E; e = e + 64u) {
                        var acc = 0.0;
                        for (var k = 0u; k < H; k = k + 1u) {
                            acc = acc + gw[g.oUW + k * E + e] * ups[k]
                                      + gw[g.oRW + k * E + e] * rps[k]
                                      + gw[g.oCW + k * E + e] * cps[k];
                        }
                        dEmb[row * E + e] = acc;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    `;

    // gg[cb[z] + n1*N2 + n2] += sum_r ga[z][r][n1] * X_z[r][n2]  for gate z = 0..2.
    //   kind 0 (recurrent): X = previous hidden state (gates U, R; zero at
    //                       t = 0) or the cached reset-hidden RH (gate C).
    //   kind 1 (input):     X = the input embedding of row r (zero for PAD).
        const WGSL_WGRAD = /* wgsl */`
    struct WP {
        M: u32, N1: u32, N2: u32, maxT: u32,
        H: u32, E: u32, S: u32, kind: u32,
        cb0: u32, cb1: u32, cb2: u32, B: u32
    };
    @group(0) @binding(0) var<uniform> w: WP;
    @group(0) @binding(1) var<storage, read> ga: array<f32>;
    @group(0) @binding(2) var<storage, read> cache: array<f32>;
    @group(0) @binding(3) var<storage, read> seq: array<u32>;
    @group(0) @binding(4) var<storage, read> gw: array<f32>;
    @group(0) @binding(5) var<storage, read_write> gg: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let z = wg.z;
        let n1 = wg.y * 16u + ty;
        let n2 = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (w.M + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let mr = t * 16u + ty;
            let vc = wg.y * 16u + tx;
            var a: f32 = 0.0;
            if (mr < w.M && vc < w.N1) { a = ga[z * w.S + mr * w.N1 + vc]; }
            tA[tx * 16u + ty] = a;
            var bv: f32 = 0.0;
            if (mr < w.M && n2 < w.N2) {
                if (w.kind == 0u) {
                    if (z == 2u) {
                        bv = cache[4u * w.S + mr * w.H + n2];
                    } else if ((mr % w.maxT) != 0u) {
                        bv = cache[(mr - 1u) * w.H + n2];
                    }
                } else {
                    let tok = seq[w.B + mr];
                    if (tok != 0u) { bv = gw[tok * w.E + n2]; }
                }
            }
            tB[ty * 16u + tx] = bv;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[kk * 16u + tx];
            }
            workgroupBarrier();
        }
        if (n1 < w.N1 && n2 < w.N2) {
            var cb = w.cb0;
            if (z == 1u) { cb = w.cb1; } else if (z == 2u) { cb = w.cb2; }
            let o = cb + n1 * w.N2 + n2;
            gg[o] = gg[o] + acc;
        }
    }
    `;

    // gg[cb[z] + h] += sum_r ga[z][r][h]   (the three bias gradients)
        const WGSL_BIAS = /* wgsl */`
    struct BP { M: u32, H: u32, S: u32, cb0: u32, cb1: u32, cb2: u32, p0: u32, p1: u32 };
    @group(0) @binding(0) var<uniform> q: BP;
    @group(0) @binding(1) var<storage, read> ga: array<f32>;
    @group(0) @binding(2) var<storage, read_write> gg: array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let i = gid.x;
        if (i >= 3u * q.H) { return; }
        let z = i / q.H;
        let h = i % q.H;
        var acc: f32 = 0.0;
        for (var r = 0u; r < q.M; r = r + 1u) { acc = acc + ga[z * q.S + r * q.H + h]; }
        var cb = q.cb0;
        if (z == 1u) { cb = q.cb1; } else if (z == 2u) { cb = q.cb2; }
        gg[cb + h] = gg[cb + h] + acc;
    }
    `;

    // Sum of squares of gr[0 .. n) into outS[slot].
        const WGSL_SUMSQR = /* wgsl */`
    struct SP { n: u32, slot: u32, p0: u32, p1: u32 };
    @group(0) @binding(0) var<uniform> s: SP;
    @group(0) @binding(1) var<storage, read> gr: array<f32>;
    @group(0) @binding(2) var<storage, read_write> outS: array<f32>;

    var<workgroup> red: array<f32, 256>;

    @compute @workgroup_size(256)
    fn main(@builtin(local_invocation_id) li: vec3<u32>) {
        let tid = li.x;
        var acc: f32 = 0.0;
        for (var i = tid; i < s.n; i = i + 256u) {
            let g = gr[i];
            acc = acc + g * g;
        }
        red[tid] = acc;
        workgroupBarrier();
        for (var k = 128u; k > 0u; k = k >> 1u) {
            if (tid < k) { red[tid] = red[tid] + red[tid + k]; }
            workgroupBarrier();
        }
        if (tid == 0u) { outS[s.slot] = red[0]; }
    }
    `;

    // ------------------------------------------------------------------
    // Engine 10: fused output-layer kernels. They do the same arithmetic in
    // the same order as logits / dh / go + gob; they only skip the gather and
    // scatter copies and the separate bias-gradient pass (fewer dispatches,
    // less memory traffic). The start-up check compares them with the
    // Engine 9 kernels and falls back to those if anything differs.
    // ------------------------------------------------------------------

    // L[m,v] = B[v] + sum_h cache[idx[m],h] * W[v,h]       (gather fused in)
        const WGSL_LOGITS_G = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> idx: array<u32>;
    @group(0) @binding(2) var<storage, read> cache: array<f32>;
    @group(0) @binding(3) var<storage, read> W: array<f32>;
    @group(0) @binding(4) var<storage, read> B: array<f32>;
    @group(0) @binding(5) var<storage, read_write> L: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let m = wg.y * 16u + ty;
        let v = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (p.H + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let k = t * 16u + tx;
            var a: f32 = 0.0;
            if (m < p.M && k < p.H) { a = cache[idx[m] * p.H + k]; }
            tA[ty * 16u + tx] = a;
            let vr = wg.x * 16u + ty;
            var b: f32 = 0.0;
            if (vr < p.V && k < p.H) { b = W[vr * p.H + k]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[tx * 16u + kk];
            }
            workgroupBarrier();
        }
        if (m < p.M && v < p.V) {
            if (v == 0u || v == 2u) { L[m * p.V + v] = 0.0; }
            else { L[m * p.V + v] = acc + B[v]; }
        }
    }
    `;

    // dhFull[idx[m],h] = sum_v D[m,v] * W[v,h]              (scatter fused in)
        const WGSL_DH_S = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> idx: array<u32>;
    @group(0) @binding(2) var<storage, read> D: array<f32>;
    @group(0) @binding(3) var<storage, read> W: array<f32>;
    @group(0) @binding(4) var<storage, read_write> dhFull: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let m = wg.y * 16u + ty;
        let h = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        let nt = (p.V + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let kx = t * 16u + tx;
            var a: f32 = 0.0;
            if (m < p.M && kx < p.V) { a = D[m * p.V + kx]; }
            tA[ty * 16u + tx] = a;
            let ky = t * 16u + ty;
            var b: f32 = 0.0;
            if (ky < p.V && h < p.H) { b = W[ky * p.H + h]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[kk * 16u + tx];
            }
            workgroupBarrier();
        }
        if (m < p.M && h < p.H) { dhFull[idx[m] * p.H + h] = acc; }
    }
    `;

    // gO[v,h] += sum_m D[m,v] * cache[idx[m],h]  (gather fused in)
    // gOB[v]  += sum_m D[m,v]                    (bias gradient fused in: the
    //            workgroups with wg.x == 0 add the column sums in row order,
    //            exactly the order of the separate gob kernel)
        const WGSL_GO_F = HDR + /* wgsl */`
    @group(0) @binding(1) var<storage, read> idx: array<u32>;
    @group(0) @binding(2) var<storage, read> cache: array<f32>;
    @group(0) @binding(3) var<storage, read> D: array<f32>;
    @group(0) @binding(4) var<storage, read_write> gO: array<f32>;
    @group(0) @binding(5) var<storage, read_write> gOB: array<f32>;

    var<workgroup> tA: array<f32, 256>;
    var<workgroup> tB: array<f32, 256>;

    @compute @workgroup_size(16, 16)
    fn main(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
        let tx = li.x;
        let ty = li.y;
        let v = wg.y * 16u + ty;
        let h = wg.x * 16u + tx;
        var acc: f32 = 0.0;
        var bacc: f32 = 0.0;
        let nt = (p.M + 15u) / 16u;
        for (var t = 0u; t < nt; t = t + 1u) {
            let mr = t * 16u + ty;
            // A tile stored transposed: tA[vLocal * 16 + k], vLocal = tx, k = ty
            let vc = wg.y * 16u + tx;
            var a: f32 = 0.0;
            if (mr < p.M && vc < p.V) { a = D[mr * p.V + vc]; }
            tA[tx * 16u + ty] = a;
            var b: f32 = 0.0;
            if (mr < p.M && h < p.H) { b = cache[idx[mr] * p.H + h]; }
            tB[ty * 16u + tx] = b;
            workgroupBarrier();
            for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                acc = acc + tA[ty * 16u + kk] * tB[kk * 16u + tx];
            }
            if (tx == 0u) {
                for (var kk = 0u; kk < 16u; kk = kk + 1u) {
                    bacc = bacc + tA[ty * 16u + kk];
                }
            }
            workgroupBarrier();
        }
        if (v < p.V && h < p.H) {
            gO[v * p.H + h] = gO[v * p.H + h] + acc;
        }
        if (wg.x == 0u && tx == 0u && v < p.V) {
            gOB[v] = gOB[v] + bacc;
        }
    }
    `;

        const WGSL = {scatter: WGSL_SCATTER, bwd: WGSL_BWD, wgrad: WGSL_WGRAD, bias: WGSL_BIAS, sumsqr: WGSL_SUMSQR,
            logits: WGSL_LOGITS, softmax: WGSL_SOFTMAX, dh: WGSL_DH, go: WGSL_GO, gob: WGSL_GOB,
            eval: WGSL_EVAL, sumsq: WGSL_SUMSQ, adam: WGSL_ADAM, fwd: WGSL_FWD, gather: WGSL_GATHER,
            logitsG: WGSL_LOGITS_G, dhS: WGSL_DH_S, goF: WGSL_GO_F};

    // ------------------------------------------------------------------
    // CPU references (Float64, the SAME arithmetic as MyAI.js)
    // ------------------------------------------------------------------

    // Output layer for M positions. Mirrors logitsFlat + softmaxDeltaInPlace
    // + outputGradBlock1 from MyAI.js. hidden: Float64Array(M*H).
        function cpuOutputLayerReference(oW, oB, V, H, hidden, targets) {
            const M = targets.length;
            const logits = new Float64Array(M * V);
            const delta = new Float64Array(M * V);
            const lossPerRow = new Float64Array(M);
            const dH = new Float64Array(M * H);
            const gO = new Float64Array(V * H);
            const gOB = new Float64Array(V);
            const buf = new Float64Array(V);

            for (let m = 0; m < M; m++) {
                const hb = m * H;
                for (let token = 0; token < V; token++) {
                    if (token === PAD || token === BOS) { buf[token] = 0; continue; }
                    let score = oB[token];
                    const o = token * H;
                    for (let h = 0; h < H; h++) score += oW[o + h] * hidden[hb + h];
                    buf[token] = score;
                }
                logits.set(buf, m * V);

                // softmaxDeltaInPlace
                let maximum = -Infinity;
                for (let i = 0; i < V; i++) {
                    if (i === PAD || i === BOS) continue;
                    if (buf[i] > maximum) maximum = buf[i];
                }
                let total = 0;
                for (let i = 0; i < V; i++) {
                    if (i === PAD || i === BOS) { buf[i] = 0; continue; }
                    const value = Math.exp(buf[i] - maximum);
                    buf[i] = value;
                    total += value;
                }
                const inverseTotal = 1 / total;
                for (let i = 0; i < V; i++) buf[i] *= inverseTotal;
                const target = targets[m];
                lossPerRow[m] = -Math.log(Math.max(buf[target], 1e-12));
                buf[target] -= 1;
                delta.set(buf, m * V);

                // outputGradBlock1
                for (let token = 0; token < V; token++) {
                    if (token === PAD || token === BOS) continue;
                    const d = buf[token];
                    if (d === 0) continue;
                    gOB[token] += d;
                    const o = token * H;
                    for (let h = 0; h < H; h++) {
                        gO[o + h] += d * hidden[hb + h];
                        dH[hb + h] += oW[o + h] * d;
                    }
                }
            }
            let lossSum = 0;
            for (let m = 0; m < M; m++) lossSum += lossPerRow[m];

            // `delta` keeps MyAI's raw buffer (a PAD/BOS target leaves -1 in its own
            // column, which the gradient loop then skips). `deltaEffective` is what
            // actually reaches the gradients: PAD/BOS columns are always 0. This is
            // the array the GPU result should be compared with.
            const deltaEffective = delta.slice();
            for (let m = 0; m < M; m++) {
                deltaEffective[m * V + PAD] = 0;
                deltaEffective[m * V + BOS] = 0;
            }
            return {logits, delta, deltaEffective, lossPerRow, lossSum, dH, gO, gOB};
        }

    // Port of MyAI.gruStepFlat: hidden states for tokenIDs[0 .. T-1],
    // T = tokenIDs.length - 1. Returns Float64Array(T*H) laid out like ws.Hs.
    // f: {E, H, emb, uW, uR, uB, rW, rR, rB, cW, cR, cB} (Float64Arrays).
        function cpuGRUForward(f, tokenIDs) {
            const H = f.H, E = f.E;
            const T = tokenIDs.length - 1;
            const Hs = new Float64Array(T * H);
            const Z = new Float64Array(H), RH = new Float64Array(H);
            const sig = x => {
                if (x >= 0) return 1 / (1 + Math.exp(-x));
                const e = Math.exp(x);
                return e / (1 + e);
            };
            const prev = new Float64Array(H);
            for (let t = 0; t < T; t++) {
                const eo = tokenIDs[t] * E;
                for (let h = 0; h < H; h++) {
                    let uv = f.uB[h], rv = f.rB[h];
                    const we = h * E, wh = h * H;
                    for (let e = 0; e < E; e++) {
                        const x = f.emb[eo + e];
                        uv += f.uW[we + e] * x;
                        rv += f.rW[we + e] * x;
                    }
                    for (let j = 0; j < H; j++) {
                        const pj = prev[j];
                        uv += f.uR[wh + j] * pj;
                        rv += f.rR[wh + j] * pj;
                    }
                    Z[h] = sig(uv);
                    RH[h] = sig(rv) * prev[h];
                }
                for (let h = 0; h < H; h++) {
                    let cv = f.cB[h];
                    const we = h * E, wh = h * H;
                    for (let e = 0; e < E; e++) cv += f.cW[we + e] * f.emb[eo + e];
                    for (let j = 0; j < H; j++) cv += f.cR[wh + j] * RH[j];
                    const n = Math.tanh(cv);
                    Hs[t * H + h] = Z[h] * prev[h] + (1 - Z[h]) * n;
                }
                for (let h = 0; h < H; h++) prev[h] = Hs[t * H + h];
            }
            return Hs;
        }

    // ------------------------------------------------------------------
    // Packing helpers: sequences -> masked positions -> back to dhOut
    // ------------------------------------------------------------------

    // seqs: [{Hs: Float64Array(T*H), tokenIDs, mask?}]
    // mask[t] = 1 means "predicting tokenIDs[t+1] is part of the loss".
        function packMaskedPositions(seqs, H) {
            let M = 0;
            for (const s of seqs) {
                const T = s.tokenIDs.length - 1;
                for (let t = 0; t < T; t++) if (!s.mask || s.mask[t] === 1) M++;
            }
            const hidden = new Float64Array(M * H);
            const targets = new Uint32Array(M);
            const seqIndex = new Int32Array(M);
            const tIndex = new Int32Array(M);
            const targetsPerSeq = new Int32Array(seqs.length);
            let r = 0;
            for (let i = 0; i < seqs.length; i++) {
                const s = seqs[i];
                const T = s.tokenIDs.length - 1;
                for (let t = 0; t < T; t++) {
                    if (s.mask && s.mask[t] !== 1) continue;
                    hidden.set(s.Hs.subarray(t * H, (t + 1) * H), r * H);
                    targets[r] = s.tokenIDs[t + 1];
                    seqIndex[r] = i;
                    tIndex[r] = t;
                    targetsPerSeq[i]++;
                    r++;
                }
            }
            return {M, H, hidden, targets, seqIndex, tIndex, targetsPerSeq};
        }

    // Returns one Float64Array(T*H) per sequence: zero everywhere except the
    // masked positions, which receive dH (same layout as MyAI's dhOut).
        function scatterDhOut(dH, pack, seqs) {
            const H = pack.H;
            const out = seqs.map(s => new Float64Array((s.tokenIDs.length - 1) * H));
            for (let r = 0; r < pack.M; r++) {
                const arr = out[pack.seqIndex[r]];
                const base = pack.tIndex[r] * H;
                for (let h = 0; h < H; h++) arr[base + h] = dH[r * H + h];
            }
            return out;
        }

    // Max abs error (and normalised by the reference's max magnitude).
        function compareArrays(name, got, ref, tol) {
            let maxAbs = 0, maxRef = 0, at = -1, bad = 0;
            for (let i = 0; i < ref.length; i++) {
                const d = Math.abs(got[i] - ref[i]);
                if (!(d <= maxAbs)) { maxAbs = d; at = i; }
                if (Math.abs(ref[i]) > maxRef) maxRef = Math.abs(ref[i]);
                if (!Number.isFinite(got[i])) bad++;
            }
            const normalised = maxAbs / Math.max(maxRef, 1e-12);
            const limit = tol === undefined ? 1e-4 : tol;
            return {name, maxAbs, maxRef, normalised, at, nonFinite: bad, tol: limit,
                pass: bad === 0 && Number.isFinite(maxAbs) && normalised <= limit};
        }


    // ------------------------------------------------------------------
    // Errors, buffer pool and memory planning (Engine 9)
    // ------------------------------------------------------------------

    // A GPU problem with a machine-readable reason. `code` is one of:
    //   batch-too-large, sequence-too-long, out-of-memory, device-lost,
    //   buffer-limit, shader-compile, non-finite, validation, unknown
        class GpuFailure extends Error {
            constructor(code, message, hint) {
                super(message);
                this.name = "GpuFailure";
                this.code = code;
                this.hint = hint || "";
            }
        }

        // Turns any error thrown by the GPU path into {code, message, hint}.
        function classifyGpuError(error) {
            if (error instanceof GpuFailure) return {code: error.code, message: error.message, hint: error.hint};
            const message = String(error && error.message ? error.message : error).split("\n")[0];
            const m = message.toLowerCase();
            let code = "unknown", hint = "";
            if (/out of memory|oom|allocation|failed to allocate|createbuffer/.test(m)) {
                code = "out-of-memory";
                hint = "Lower gpuMemoryBudgetMB or the training batch size.";
            } else if (/device.*(lost|destroyed)|lost.*device|context lost/.test(m)) {
                code = "device-lost";
                hint = "The browser reset the GPU; weights since the last sync are lost.";
            } else if (/exceeds?.*(limit|size)|binding size|maxstoragebuffer|buffer limit|too large/.test(m)) {
                code = "buffer-limit";
                hint = "A buffer exceeds this device's limits; reduce the hidden size or vocabulary.";
            } else if (/wgsl|shader|compile/.test(m)) {
                code = "shader-compile";
                hint = "This browser's WebGPU rejected a kernel.";
            } else if (/non-?finite|nan|infinity|invalid output|invalid loss/.test(m)) {
                code = "non-finite";
                hint = "The GPU produced NaN or Infinity (try a lower learning rate).";
            } else if (/validation|invalid|binding|usage/.test(m)) {
                code = "validation";
                hint = "WebGPU reported a validation error.";
            }
            return {code, message, hint};
        }

        // Named, reusable GPU buffers. acquire() hands back the existing buffer
        // when it is big enough and only allocates when it has to grow (geometric
        // growth, capped). Replaced buffers wait in a graveyard until the caller
        // knows the GPU is finished with them (flushGraveyard).
        class GpuBufferPool {
            constructor(device) {
                this.device = device;
                this.entries = new Map();
                this.graveyard = [];
                this.version = 0;
                this.counters = {allocations: 0, reuses: 0, growths: 0, bytesAllocatedTotal: 0};
            }

            acquire(name, bytes, usage, capBytes) {
                bytes = Math.max(16, Math.ceil(bytes / 4) * 4);
                const e = this.entries.get(name);
                if (e && e.capacity >= bytes) {
                    this.counters.reuses++;
                    return {buffer: e.buffer, grew: false};
                }
                let target = bytes;
                if (e) target = Math.max(bytes, Math.ceil(e.capacity * 1.5 / 4) * 4);
                if (capBytes) target = Math.min(target, Math.max(bytes, Math.ceil(capBytes / 4) * 4));
                const buffer = this.device.createBuffer({size: target, usage, label: name});
                this.counters.allocations++;
                this.counters.bytesAllocatedTotal += target;
                if (e) {
                    this.counters.growths++;
                    this.graveyard.push(e.buffer);
                }
                this.entries.set(name, {buffer, capacity: target, usage});
                this.version++;
                return {buffer, grew: true};
            }

            flushGraveyard() {
                for (const b of this.graveyard) { try { b.destroy(); } catch (e) { /* ignore */ } }
                this.graveyard.length = 0;
            }

            liveBytes() {
                let n = 0;
                for (const e of this.entries.values()) n += e.capacity;
                return n;
            }

            report() {
                const buffers = [];
                for (const [name, e] of this.entries) buffers.push({name, bytes: e.capacity});
                return {...this.counters, version: this.version, liveBytes: this.liveBytes(), buffers};
            }

            destroyAll() {
                this.flushGraveyard();
                for (const e of this.entries.values()) { try { e.buffer.destroy(); } catch (x) { /* ignore */ } }
                this.entries.clear();
            }
        }


        // Chooses, by measurement, how aggressively a batch is split into
        // length-sorted chunks. Candidates differ in `overheadRows`: the price of one
        // extra chunk expressed in padded rows (Infinity = never split beyond what
        // memory requires, the Engine 9/10 behaviour, always candidate 0 and the
        // fallback). Every candidate gets `trials` counted batches in round-robin
        // order (after `warmup` uncounted baseline batches); the winner is the one
        // with the lowest median time per real token, and it must beat the baseline
        // by `margin` to be adopted. The test repeats every `recheckEvery` batches,
        // because the best choice depends on the GPU and on the data.
        class PaddingTuner {
            constructor(candidates, o) {
                const opt = o || {};
                this.candidates = candidates;
                this.trials = Math.max(1, opt.trials || 4);
                this.warmup = Math.max(0, opt.warmup === undefined ? 3 : opt.warmup);
                this.recheckEvery = Math.max(10, opt.recheckEvery || 400);
                this.margin = opt.margin === undefined ? 0.03 : opt.margin;
                this.chosen = candidates[0];
                this.samples = new Map();
                this.decisions = [];
                this.sinceDecision = 0;
                this.pending = 0;
                this._schedule(this.warmup, this.trials);
            }

            _schedule(warm, trials) {
                this.queue = [];
                for (let i = 0; i < warm; i++) this.queue.push({c: this.candidates[0], counted: false});
                for (let t = 0; t < trials; t++) for (const c of this.candidates) this.queue.push({c, counted: true});
                this.samples = new Map(this.candidates.map(c => [c.name, []]));
                this.exploring = true;
            }

            // -> {candidate, counted}. counted batches must be passed to record().
            pick() {
                if (this.queue.length) {
                    const item = this.queue.shift();
                    if (item.counted) this.pending++;
                    return item;
                }
                return {c: this.chosen, counted: false};
            }

            record(name, ms, realTokens) {
                const list = this.samples.get(name);
                if (!list || !(realTokens > 0) || !Number.isFinite(ms)) { this.pending = Math.max(0, this.pending - 1); return; }
                this.pending = Math.max(0, this.pending - 1);
                list.push(ms / realTokens);
                if (this.exploring && !this.queue.length && this.pending === 0) this._decide();
            }

            noteBatch() {
                if (this.exploring) return;
                if (++this.sinceDecision >= this.recheckEvery) {
                    this.sinceDecision = 0;
                    this._schedule(0, Math.max(2, Math.floor(this.trials / 2)));
                }
            }

            _median(list) {
                if (!list.length) return null;
                const a = list.slice().sort((x, y) => x - y);
                const m = a.length >> 1;
                return a.length % 2 ? a[m] : 0.5 * (a[m - 1] + a[m]);
            }

            _decide() {
                const base = this.candidates[0];
                const med = new Map();
                for (const c of this.candidates) med.set(c.name, this._median(this.samples.get(c.name)));
                let best = base, bestV = med.get(base.name);
                for (const c of this.candidates) {
                    const v = med.get(c.name);
                    if (v !== null && bestV !== null && v < bestV) { best = c; bestV = v; }
                }
                const baseV = med.get(base.name);
                const adopt = best !== base && baseV !== null && bestV < baseV * (1 - this.margin);
                this.chosen = adopt ? best : base;
                const msPerKToken = {};
                for (const c of this.candidates) { const v = med.get(c.name); msPerKToken[c.name] = v === null ? null : +(v * 1000).toFixed(4); }
                this.decisions.push({chosen: this.chosen.name, msPerKToken, samples: this.candidates.map(c => this.samples.get(c.name).length)});
                if (this.decisions.length > 12) this.decisions.shift();
                this.exploring = false;
                this.sinceDecision = 0;
            }

            summary() {
                return {chosen: this.chosen.name, exploring: this.exploring, decisions: this.decisions.slice(),
                    candidates: this.candidates.map(c => ({name: c.name, overheadRows: Number.isFinite(c.overheadRows) ? c.overheadRows : "never split"}))};
            }
        }

        const DEFAULT_PADDING_CANDIDATES = [
            {name: "whole", overheadRows: Infinity},
            {name: "split-4096", overheadRows: 4096},
            {name: "split-1024", overheadRows: 1024},
            {name: "split-256", overheadRows: 256}
        ];
        // One tuner per model shape for the whole page session, so a new training
        // run does not have to repeat the exploration.
        const PADDING_TUNERS = new Map();

        const MB = 1024 * 1024;

        // ------------------------------------------------------------------
        // Engine 10: packed sequences and prepared chunks. Everything here is
        // plain typed-array work, so it can run while the GPU is busy, and the
        // per-sequence part is cached for as long as the sequence object lives
        // (a cached dataset keeps its sequences between training runs).
        // ------------------------------------------------------------------
        const seqPackCache = new WeakMap();

        // {T, tokens: Uint32Array(T) inputs, scoredPos: positions that count
        // toward the loss, scoredTgt: the token predicted at each of them}
        function seqPack(seq) {
            const tokens = seq.tokens, mask = seq.targetMask;
            let p = seqPackCache.get(seq);
            if (p && p.src === tokens && p.maskSrc === mask && p.len === tokens.length) return p;
            const T = tokens.length - 1;
            const t32 = new Uint32Array(T);
            let cnt = 0;
            for (let t = 0; t < T; t++) {
                t32[t] = tokens[t];
                if (!mask || mask[t] === 1) cnt++;
            }
            const pos = new Uint32Array(cnt), tgt = new Uint32Array(cnt);
            let r = 0;
            for (let t = 0; t < T; t++) {
                if (!mask || mask[t] === 1) { pos[r] = t; tgt[r] = tokens[t + 1]; r++; }
            }
            p = {src: tokens, maskSrc: mask, len: tokens.length, T, tokens: t32, scoredPos: pos, scoredTgt: tgt};
            seqPackCache.set(seq, p);
            return p;
        }

        // Upload arrays for one chunk: arr = [T per sequence | tokens, row-major
        // B x maxT], idx = row index (b * maxT + t) of every scored position,
        // tg = its target token, counts = scored positions per sequence.
        function packChunk(seqs, order, maxT) {
            const B = order.length;
            const packs = new Array(B);
            let M = 0;
            for (let k = 0; k < B; k++) { packs[k] = seqPack(seqs[order[k]]); M += packs[k].scoredPos.length; }
            if (M < 1) throw new GpuFailure("validation", "A chunk has no scored positions.");
            const arr = new Uint32Array(B + B * maxT);
            const idx = new Uint32Array(M), tg = new Uint32Array(M), counts = new Uint32Array(B);
            let r = 0;
            for (let k = 0; k < B; k++) {
                const p = packs[k], base = k * maxT;
                arr[k] = p.T;
                arr.set(p.tokens, B + base);
                const n = p.scoredPos.length;
                counts[k] = n;
                for (let j = 0; j < n; j++) { idx[r] = base + p.scoredPos[j]; tg[r] = p.scoredTgt[j]; r++; }
            }
            return {B, maxT, M, arr, idx, tg, counts, order: order.slice(), rows: B * maxT,
                bytes: arr.byteLength + idx.byteLength + tg.byteLength + counts.byteLength};
        }

    // ------------------------------------------------------------------
    // The GPU engine
    // ------------------------------------------------------------------
        class MyAIGPU {

            // Memory plan for one model on one device. o: {V, H, E, maxPositions,
            // maxBind (bytes), budgetBytes}. rowCap = how many (sequence x time step)
            // rows one GPU chunk can hold: limited by the biggest single buffer
            // (the 5-plane forward cache) and by the memory budget. Pure arithmetic,
            // so it can also be used before a GPU exists.
            static planMemory(o) {
                const V = o.V, H = o.H, E = o.E, P = Math.max(1, o.maxPositions || 4096);
                const maxBind = o.maxBind || 128 * MB;
                const budget = o.budgetBytes || 256 * MB;
                const gwLen = V * E + 3 * (H * E + H * H + H), D = gwLen - V * E;
                const fixedFloats = 4 * V * H + 4 * V + P * V + 2 * P * H + 4 * P +
                    gwLen + 3 * D + (P * H + P + 1) + 2 * P;
                const fixedBytes = fixedFloats * 4;
                const stagingCopies = Math.max(1, Math.floor(o.stagingCopies) || 1);   // 2 = pipelined read-back
                const floatsPerRow = 9 * H + 2 * E + 3 + (stagingCopies - 1) * (E + 1);   // cache 5H, gates 3H, dh H, dEmb E, loss, staging E+1 (each copy), token
                const bytesPerRow = floatsPerRow * 4;
                const bindRows = Math.floor(maxBind / (4 * Math.max(5 * H, E, 1)));
                const budgetRows = Math.floor(Math.max(budget - fixedBytes, 16 * MB) / bytesPerRow);
                const rowCap = Math.max(1, Math.min(bindRows, budgetRows, 1 << 20));
                const seqCap = Math.min(4096, 65535);
                return {V, H, E, maxPositions: P, maxBindBytes: maxBind, budgetBytes: budget, stagingCopies,
                    fixedBytes, bytesPerRow, bindRows, budgetRows, rowCap, seqCap,
                    rowCapBytes: rowCap * bytesPerRow};
            }

            // How a batch of `batchSize` sequences, each up to `maxLen` tokens
            // (worst case), would be split into chunks with this plan.
            static chunkEstimate(plan, batchSize, maxLen) {
                const T = Math.max(1, maxLen);
                const perChunk = Math.max(1, Math.min(plan.seqCap, Math.floor(plan.rowCap / T)));
                const chunks = Math.ceil(batchSize / perChunk);
                const rowsPerChunk = Math.min(batchSize, perChunk) * T;
                return {sequencesPerChunk: perChunk, chunks, rowsPerChunk,
                    estimatedChunkMB: +((rowsPerChunk * plan.bytesPerRow) / MB).toFixed(1),
                    fits: T <= plan.rowCap};
            }

            // Reports what this JavaScript environment can do. Run it from inside
            // the real extension runtime (not DevTools) to see what you actually get.
            static async probeRuntime() {
                const g = typeof globalThis !== "undefined" ? globalThis : {};
                const r = {
                    hasNavigator: typeof navigator !== "undefined",
                    hasNavigatorGPU: typeof navigator !== "undefined" && !!navigator.gpu,
                    isSecureContext: !!g.isSecureContext,
                    crossOriginIsolated: !!g.crossOriginIsolated,
                    inWorker: typeof WorkerGlobalScope !== "undefined" &&
                        typeof self !== "undefined" && self instanceof WorkerGlobalScope,
                    inIframe: (() => { try { return g.self !== g.top; } catch (e) { return true; } })(),
                    scratchPresent: typeof Scratch !== "undefined",
                    unsandboxed: (typeof Scratch !== "undefined" && Scratch.extensions)
                        ? !!Scratch.extensions.unsandboxed : null,
                    userAgent: typeof navigator !== "undefined" ? navigator.userAgent : null,
                    adapter: null, features: [], limits: null, smokeTest: null, error: null
                };
                if (!r.hasNavigatorGPU) { r.error = "navigator.gpu is not available here."; return r; }
                try {
                    const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
                    if (!adapter) { r.error = "requestAdapter() returned null (no usable GPU / blocked)."; return r; }
                    let info = adapter.info || null;
                    if (!info && adapter.requestAdapterInfo) { try { info = await adapter.requestAdapterInfo(); } catch (e) { /* ignore */ } }
                    r.adapter = info ? {vendor: info.vendor, architecture: info.architecture,
                        device: info.device, description: info.description} : "unknown";
                    r.features = Array.from(adapter.features || []);
                    const L = adapter.limits;
                    r.limits = {
                        maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
                        maxBufferSize: L.maxBufferSize,
                        maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
                        maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
                        maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
                        maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage
                    };
                    const device = await adapter.requestDevice();
                    // Smoke test: out[i] = in[i] * 2 + 1
                    const mod = device.createShaderModule({code: /* wgsl */`
    @group(0) @binding(0) var<storage, read_write> d: array<f32>;
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) g: vec3<u32>) {
        if (g.x < arrayLength(&d)) { d[g.x] = d[g.x] * 2.0 + 1.0; }
    }`});
                    const info2 = await mod.getCompilationInfo();
                    const errs = info2.messages.filter(m => m.type === "error");
                    if (errs.length) throw new Error("WGSL compile error: " + errs.map(e => e.message).join("; "));
                    const pipe = device.createComputePipeline({layout: "auto", compute: {module: mod, entryPoint: "main"}});
                    const n = 256;
                    const buf = device.createBuffer({size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC});
                    const stage = device.createBuffer({size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
                    const inp = new Float32Array(n); for (let i = 0; i < n; i++) inp[i] = i;
                    device.queue.writeBuffer(buf, 0, inp);
                    const bg = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: buf}}]});
                    const enc = device.createCommandEncoder();
                    const pass = enc.beginComputePass();
                    pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(n / 64); pass.end();
                    enc.copyBufferToBuffer(buf, 0, stage, 0, n * 4);
                    device.queue.submit([enc.finish()]);
                    await stage.mapAsync(GPUMapMode.READ);
                    const out = new Float32Array(stage.getMappedRange().slice(0));
                    stage.unmap();
                    let ok = true;
                    for (let i = 0; i < n; i++) if (out[i] !== i * 2 + 1) { ok = false; break; }
                    r.smokeTest = ok ? "PASS" : "FAIL (wrong values)";
                    buf.destroy(); stage.destroy(); device.destroy();
                } catch (e) {
                    r.error = String(e && e.message || e);
                }
                return r;
            }

            // opts: {V, H, maxPositions=2048, log=console.log}
            static async create(opts) {
                if (typeof navigator === "undefined" || !navigator.gpu) {
                    throw new Error("WebGPU (navigator.gpu) is not available in this environment.");
                }
                const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
                if (!adapter) throw new Error("No WebGPU adapter available.");
                // Ask for bigger storage buffers than the 128 MiB default when the
                // adapter offers them (more rows per chunk); plain request if refused.
                let device = null;
                try {
                    const al = adapter.limits || {};
                    const want = 512 * MB;
                    const required = {};
                    if (al.maxStorageBufferBindingSize > 128 * MB) required.maxStorageBufferBindingSize = Math.min(al.maxStorageBufferBindingSize, want);
                    if (al.maxBufferSize > 256 * MB) required.maxBufferSize = Math.min(al.maxBufferSize, want);
                    if (Object.keys(required).length) device = await adapter.requestDevice({requiredLimits: required});
                } catch (e) { device = null; }
                if (!device) device = await adapter.requestDevice();
                const self = new MyAIGPU(device, adapter, opts);
                await self._init();
                return self;
            }

            constructor(device, adapter, opts) {
                this.device = device;
                this.adapter = adapter;
                this.V = opts.V;
                this.H = opts.H;
                this.log = opts.log || (() => {});
                const lim = device.limits;
                const maxBind = Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize);
                let maxP = Math.max(1, opts.maxPositions || 2048);
                maxP = Math.min(maxP, Math.floor(maxBind / (this.V * 4)));
                if (this.V * this.H * 4 > maxBind) {
                    throw new Error("Output weights (" + (this.V * this.H * 4) + " bytes) exceed the device's buffer limit (" + maxBind + ").");
                }
                if (maxP < 1) throw new Error("Vocabulary too large for one logits row on this device.");
                this.maxPositions = maxP;
                this.budgetBytes = Math.max(32, Number.isFinite(opts.memoryBudgetMB) ? opts.memoryBudgetMB : 256) * MB;
                this.maxBind = maxBind;
                this.pool = new GpuBufferPool(device);
                this.deviceLost = null;
                this.stats = {batches: 0, chunks: 0, rows: 0, realTokens: 0, maxChunksInBatch: 0, chunkMs: 0,
                    waitMs: 0, submits: 0, fastBatches: 0, prepHits: 0, pipelinedChunks: 0};
                // Engine 10 fast path. Everything stays off (= Engine 9) until the caller's
                // start-up check has passed and switches it on.
                this.stagingCopies = opts.pipeline === false ? 1 : 2;
                this.fast = {enabled: false, fused: false, pipeline: false, precompute: false, reason: null};
                this.fastReady = false;
                this.wantSecondStaging = false;
                this.lastBatch = null;
                if (device.lost && device.lost.then) {
                    device.lost.then(info => { this.deviceLost = info || {reason: "unknown"}; });
                }
                this.errors = [];
                device.addEventListener && device.addEventListener("uncapturederror", e => {
                    this.errors.push(String(e.error && e.error.message || e.error));
                });
                this.weightsLoaded = false;
                this.destroyed = false;
            }

            async _module(name, code) {
                const mod = this.device.createShaderModule({code, label: name});
                const info = await mod.getCompilationInfo();
                const errs = info.messages.filter(m => m.type === "error");
                if (errs.length) {
                    throw new Error("WGSL compile error in '" + name + "':\n" +
                        errs.map(e => "  line " + e.lineNum + ":" + e.linePos + "  " + e.message).join("\n"));
                }
                return mod;
            }

            async _init() {
                const d = this.device, V = this.V, H = this.H, P = this.maxPositions;
                const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
                const mk = (size, usage, label) => d.createBuffer({size: Math.max(16, Math.ceil(size / 4) * 4), usage, label});

                this.b = {
                    uni: mk(16, GPUBufferUsage.UNIFORM | CD, "params"),
                    hid: mk(P * H * 4, S | CD, "hidden"),
                    tgt: mk(P * 4, S | CD, "targets"),
                    W: mk(V * H * 4, S | CD | CS, "outW"),
                    B: mk(V * 4, S | CD | CS, "outB"),
                    L: mk(P * V * 4, S | CD | CS, "logits/delta"),
                    loss: mk(P * 4, S | CS, "lossPerRow"),
                    dH: mk(P * H * 4, S | CS, "dH"),
                    gO: mk(V * H * 4, S | CD | CS, "gradOutW"),
                    gOB: mk(V * 4, S | CD | CS, "gradOutB"),
                    // stage 3/4: evaluation, gradient norm, GPU Adam
                    rank: mk(P * 4, S | CS, "rankPerRow"),
                    sumsq: mk(16, S | CS, "gradSumSquares"),
                    uniAW: mk(48, GPUBufferUsage.UNIFORM | CD, "adamParamsW"),
                    uniAB: mk(48, GPUBufferUsage.UNIFORM | CD, "adamParamsB"),
                    mW: mk(V * H * 4, S | CD | CS, "adamM_W"),
                    vW: mk(V * H * 4, S | CD | CS, "adamV_W"),
                    mB: mk(V * 4, S | CD | CS, "adamM_B"),
                    vB: mk(V * 4, S | CD | CS, "adamV_B")
                };
                // dH, loss and (optionally) the gradient sum of squares.
                this.staging = mk((P * H + P + 1) * 4, GPUBufferUsage.MAP_READ | CD, "staging");
                // loss + rank for evaluation chunks.
                this.stagingE = mk(P * 2 * 4, GPUBufferUsage.MAP_READ | CD, "stagingEval");

                const pipe = async (name, code) => {
                    const module = await this._module(name, code);
                    return d.createComputePipeline({layout: "auto", compute: {module, entryPoint: "main"}, label: name});
                };
                this.pipes = {
                    logits: await pipe("logits", WGSL.logits),
                    softmax: await pipe("softmax", WGSL.softmax),
                    dh: await pipe("dh", WGSL.dh),
                    go: await pipe("go", WGSL.go),
                    gob: await pipe("gob", WGSL.gob),
                    eval: await pipe("eval", WGSL.eval),
                    sumsq: await pipe("sumsq", WGSL.sumsq),
                    adam: await pipe("adam", WGSL.adam)
                };
                const bg = (pipeline, buffers) => d.createBindGroup({
                    layout: pipeline.getBindGroupLayout(0),
                    entries: buffers.map((buffer, i) => ({binding: i, resource: {buffer}}))
                });
                const b = this.b;
                this.groups = {
                    logits: bg(this.pipes.logits, [b.uni, b.hid, b.W, b.B, b.L]),
                    softmax: bg(this.pipes.softmax, [b.uni, b.tgt, b.L, b.loss]),
                    dh: bg(this.pipes.dh, [b.uni, b.L, b.W, b.dH]),
                    go: bg(this.pipes.go, [b.uni, b.L, b.hid, b.gO]),
                    gob: bg(this.pipes.gob, [b.uni, b.L, b.gOB]),
                    eval: bg(this.pipes.eval, [b.uni, b.tgt, b.L, b.loss, b.rank]),
                    sumsq: bg(this.pipes.sumsq, [b.uni, b.gO, b.gOB, b.sumsq]),
                    adamW: bg(this.pipes.adam, [b.uniAW, b.W, b.gO, b.mW, b.vW]),
                    adamB: bg(this.pipes.adam, [b.uniAB, b.B, b.gOB, b.mB, b.vB])
                };
                this.clearGradients();
                {
                    const enc = d.createCommandEncoder();
                    for (const k of ["mW", "vW", "mB", "vB"]) enc.clearBuffer(b[k]);
                    d.queue.submit([enc.finish()]);
                }
            }

            // oW: V*H row-major (Float64Array/Float32Array), oB: V.
            uploadOutputWeights(oW, oB) {
                if (oW.length !== this.V * this.H || oB.length !== this.V) {
                    throw new Error("Output weight/bias size does not match this GPU engine (V=" + this.V + ", H=" + this.H + ").");
                }
                this.device.queue.writeBuffer(this.b.W, 0, new Float32Array(oW));
                this.device.queue.writeBuffer(this.b.B, 0, new Float32Array(oB));
                this.weightsLoaded = true;
            }

            clearGradients() {
                const enc = this.device.createCommandEncoder();
                enc.clearBuffer(this.b.gO);
                enc.clearBuffer(this.b.gOB);
                this.device.queue.submit([enc.finish()]);
            }

            async _readBuffer(buffer, bytes) {
                const size = Math.ceil(bytes / 4) * 4;
                const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
                // One pooled read-back buffer is reused; if two reads ever overlap
                // the second one falls back to a temporary buffer.
                const pooled = !this._readBusy;
                this._readBusy = true;
                const tmp = pooled ? this.pool.acquire("readback", size, usage).buffer
                    : this.device.createBuffer({size, usage});
                try {
                    const enc = this.device.createCommandEncoder();
                    enc.copyBufferToBuffer(buffer, 0, tmp, 0, size);
                    this.device.queue.submit([enc.finish()]);
                    await tmp.mapAsync(GPUMapMode.READ, 0, size);
                    const out = new Float32Array(tmp.getMappedRange(0, size).slice(0, bytes));
                    tmp.unmap();
                    return out;
                } finally {
                    if (pooled) { this._readBusy = false; this.pool.flushGraveyard(); }
                    else tmp.destroy();
                }
            }

            // Accumulated gradient SUMS since the last clearGradients().
            async readGradients() {
                return {
                    gO: await this._readBuffer(this.b.gO, this.V * this.H * 4),
                    gOB: await this._readBuffer(this.b.gOB, this.V * 4)
                };
            }

            async readWeights() {
                return {
                    oW: await this._readBuffer(this.b.W, this.V * this.H * 4),
                    oB: await this._readBuffer(this.b.B, this.V * 4)
                };
            }

            // hidden: Float64Array|Float32Array (M*H), targets: Uint32Array|Int32Array (M).
            // opts.capture = true also returns logits and delta (M*V each) for parity tests.
            // Adds to the resident gradients (gO, gOB) and returns per-batch results.
            async outputLayerBatch(hidden, targets, opts) {
                if (!this.weightsLoaded) throw new Error("Call uploadOutputWeights() first.");
                const capture = !!(opts && opts.capture);
                const wantSumSq = !!(opts && opts.sumSquares);
                let sumSquares = null;
                const V = this.V, H = this.H, d = this.device, b = this.b;
                const M = targets.length;
                const gather = (opts && opts.gather) ? opts.gather : null;
                if (!gather && hidden.length !== M * H) throw new Error("hidden must have M*H entries.");

                const lossPerRow = new Float32Array(M);
                const dH = new Float32Array(M * H);
                const logits = capture ? new Float32Array(M * V) : null;
                const delta = capture ? new Float32Array(M * V) : null;
                const timings = {submitMs: 0, gpuWaitMs: 0, readbackMs: 0, totalMs: 0, chunks: 0};
                const tStart = now();

                for (let start = 0; start < M; start += this.maxPositions) {
                    const m = Math.min(this.maxPositions, M - start);
                    const t0 = now();
                    if (gather) {
                        d.queue.writeBuffer(b.idx, 0, new Uint32Array(gather.idx.subarray(start, start + m)));
                        d.queue.writeBuffer(b.uniGG, 0, new Uint32Array([m, H, 0, 0]));
                    } else {
                        d.queue.writeBuffer(b.hid, 0, new Float32Array(hidden.subarray(start * H, (start + m) * H)));
                    }
                    d.queue.writeBuffer(b.tgt, 0, new Uint32Array(targets.subarray(start, start + m)));
                    d.queue.writeBuffer(b.uni, 0, new Uint32Array([m, V, H, 0]));

                    const enc = d.createCommandEncoder();
                    const run = (name, x, y) => {
                        const pass = enc.beginComputePass();
                        pass.setPipeline(this.pipes[name]);
                        pass.setBindGroup(0, this.groups[name]);
                        pass.dispatchWorkgroups(x, y || 1, 1);
                        pass.end();
                    };
                    if (gather) run("gather", Math.ceil(m * H / 64), 1);
                    run("logits", Math.ceil(V / 16), Math.ceil(m / 16));
                    let dbgLogits = null, dbgDelta = null;
                    if (capture) {
                        dbgLogits = d.createBuffer({size: m * V * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
                        enc.copyBufferToBuffer(b.L, 0, dbgLogits, 0, m * V * 4);
                    }
                    run("softmax", m, 1);
                    if (capture) {
                        dbgDelta = d.createBuffer({size: m * V * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
                        enc.copyBufferToBuffer(b.L, 0, dbgDelta, 0, m * V * 4);
                    }
                    run("dh", Math.ceil(H / 16), Math.ceil(m / 16));
                    run("go", Math.ceil(H / 16), Math.ceil(V / 16));
                    run("gob", Math.ceil(V / 64), 1);
                    // The gradient sum of squares is only meaningful after the
                    // LAST chunk (gO / gOB accumulate over all chunks).
                    const lastChunk = start + m >= M;
                    const readSumSq = wantSumSq && lastChunk;
                    if (readSumSq) run("sumsq", 1, 1);
                    enc.copyBufferToBuffer(b.dH, 0, this.staging, 0, m * H * 4);
                    enc.copyBufferToBuffer(b.loss, 0, this.staging, m * H * 4, m * 4);
                    if (readSumSq) enc.copyBufferToBuffer(b.sumsq, 0, this.staging, (m * H + m) * 4, 4);
                    d.queue.submit([enc.finish()]);
                    const t1 = now();
                    await d.queue.onSubmittedWorkDone();
                    const t2 = now();
                    const readN = m * H + m + (readSumSq ? 1 : 0);
                    await this.staging.mapAsync(GPUMapMode.READ, 0, readN * 4);
                    const mapped = new Float32Array(this.staging.getMappedRange(0, readN * 4));
                    dH.set(mapped.subarray(0, m * H), start * H);
                    lossPerRow.set(mapped.subarray(m * H, m * H + m), start);
                    if (readSumSq) sumSquares = mapped[m * H + m];
                    this.staging.unmap();
                    if (capture) {
                        await dbgLogits.mapAsync(GPUMapMode.READ);
                        logits.set(new Float32Array(dbgLogits.getMappedRange()), start * V);
                        dbgLogits.unmap(); dbgLogits.destroy();
                        await dbgDelta.mapAsync(GPUMapMode.READ);
                        delta.set(new Float32Array(dbgDelta.getMappedRange()), start * V);
                        dbgDelta.unmap(); dbgDelta.destroy();
                    }
                    const t3 = now();
                    timings.submitMs += t1 - t0;
                    timings.gpuWaitMs += t2 - t1;
                    timings.readbackMs += t3 - t2;
                    timings.chunks++;
                }
                timings.totalMs = now() - tStart;

                let lossSum = 0;
                for (let i = 0; i < M; i++) lossSum += lossPerRow[i];
                if (this.errors.length) throw new Error("WebGPU reported errors:\n" + this.errors.join("\n"));
                return {M, lossSum, lossPerRow, dH, logits, delta, sumSquares, timings};
            }

            // ---------------- stage 3: evaluation (no gradients) ----------------
            // hidden: M*H, targets: M. Returns per-row loss (and rank when
            // opts.rank). Uses the weights currently resident on the GPU.
            async evalRows(hidden, targets, opts) {
                if (!this.weightsLoaded) throw new Error("Call uploadOutputWeights() first.");
                const wantRank = !!(opts && opts.rank);
                const V = this.V, H = this.H, d = this.device, b = this.b;
                const M = targets.length;
                if (hidden.length !== M * H) throw new Error("hidden must have M*H entries.");
                const lossPerRow = new Float32Array(M);
                const rank = wantRank ? new Uint32Array(M) : null;
                for (let start = 0; start < M; start += this.maxPositions) {
                    const m = Math.min(this.maxPositions, M - start);
                    d.queue.writeBuffer(b.hid, 0, new Float32Array(hidden.subarray(start * H, (start + m) * H)));
                    d.queue.writeBuffer(b.tgt, 0, new Uint32Array(targets.subarray(start, start + m)));
                    d.queue.writeBuffer(b.uni, 0, new Uint32Array([m, V, H, 0]));
                    const enc = d.createCommandEncoder();
                    const run = (name, x, y) => {
                        const pass = enc.beginComputePass();
                        pass.setPipeline(this.pipes[name]);
                        pass.setBindGroup(0, this.groups[name]);
                        pass.dispatchWorkgroups(x, y || 1, 1);
                        pass.end();
                    };
                    run("logits", Math.ceil(V / 16), Math.ceil(m / 16));
                    run("eval", m, 1);
                    enc.copyBufferToBuffer(b.loss, 0, this.stagingE, 0, m * 4);
                    if (wantRank) enc.copyBufferToBuffer(b.rank, 0, this.stagingE, m * 4, m * 4);
                    d.queue.submit([enc.finish()]);
                    const n = wantRank ? 2 * m : m;
                    await this.stagingE.mapAsync(GPUMapMode.READ, 0, n * 4);
                    const raw = this.stagingE.getMappedRange(0, n * 4).slice(0);
                    this.stagingE.unmap();
                    lossPerRow.set(new Float32Array(raw, 0, m), start);
                    if (wantRank) rank.set(new Uint32Array(raw, m * 4, m), start);
                }
                if (this.errors.length) throw new Error("WebGPU reported errors:\n" + this.errors.join("\n"));
                return {M, lossPerRow, rank};
            }

            // ---------------- stage 4: Adam on the GPU ----------------
            // Moments for the output layer; arrays are Float64/Float32.
            uploadAdamState(mW, vW, mB, vB) {
                const q = this.device.queue, b = this.b;
                if (mW.length !== this.V * this.H || vW.length !== this.V * this.H ||
                    mB.length !== this.V || vB.length !== this.V) {
                    throw new Error("Adam state size does not match this GPU engine.");
                }
                q.writeBuffer(b.mW, 0, new Float32Array(mW));
                q.writeBuffer(b.vW, 0, new Float32Array(vW));
                q.writeBuffer(b.mB, 0, new Float32Array(mB));
                q.writeBuffer(b.vB, 0, new Float32Array(vB));
            }

            // h: {factor, stepSize, invC2, b1, omb1, b2, omb2, eps}. Queued on
            // the GPU timeline; nothing is awaited (later work runs after it).
            adamStepOutput(h) {
                const d = this.device, b = this.b;
                const pack = n => {
                    const ab = new ArrayBuffer(48);
                    const u = new Uint32Array(ab), f = new Float32Array(ab);
                    u[0] = n;
                    f[1] = h.factor; f[2] = h.stepSize; f[3] = h.invC2;
                    f[4] = h.b1; f[5] = h.omb1; f[6] = h.b2; f[7] = h.omb2;
                    f[8] = h.eps;
                    return ab;
                };
                const nW = this.V * this.H, nB = this.V;
                d.queue.writeBuffer(b.uniAW, 0, pack(nW));
                d.queue.writeBuffer(b.uniAB, 0, pack(nB));
                const enc = d.createCommandEncoder();
                const run = (name, n) => {
                    const pass = enc.beginComputePass();
                    pass.setPipeline(this.pipes.adam);
                    pass.setBindGroup(0, this.groups[name]);
                    pass.dispatchWorkgroups(Math.ceil(n / 256), 1, 1);
                    pass.end();
                };
                run("adamW", nW);
                run("adamB", nB);
                d.queue.submit([enc.finish()]);
            }

            // ---------------- stage 5: GRU forward on the GPU ----------------
            // Created on first use (so a problem here never disables the rest).
            async _ensureGru(E) {
                if (this.gruReady) {
                    if (E !== this.E) throw new Error("Embedding size changed.");
                    return;
                }
                // Errors raised while building this OPTIONAL feature are caught here
                // so they never poison the rest of the engine.
                this.device.pushErrorScope("validation");
                let failure = null;
                try {
                    await this._buildGru(E);
                } catch (error) {
                    failure = error;
                }
                const scoped = await this.device.popErrorScope();
                if (failure || scoped) {
                    this.gruReady = false;
                    throw failure || new Error("GPU forward setup failed: " + scoped.message);
                }
            }

            async _buildGru(E) {
                const d = this.device, V = this.V, H = this.H, P = this.maxPositions;
                if (H > 256) throw new GpuFailure("buffer-limit", "GPU forward supports hidden sizes up to 256.");
                const gwLen = V * E + 3 * (H * E + H * H + H);
                if (gwLen * 4 > this.maxBind) throw new GpuFailure("buffer-limit", "GRU weights exceed the device buffer limit.");
                this.E = E;
                this.gwLen = gwLen;
                this.plan = MyAIGPU.planMemory({V, H, E, maxPositions: P, maxBind: this.maxBind, budgetBytes: this.budgetBytes,
                    stagingCopies: this.stagingCopies});
                this.rowCap = this.plan.rowCap;
                this.seqCap = this.plan.seqCap;
                const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
                const mk = (size, usage, label) => d.createBuffer({size: Math.max(16, Math.ceil(size / 4) * 4), usage, label});
                const b = this.b;
                b.gw = mk(gwLen * 4, S | CD | CS, "gruWeights");
                b.idx = mk(P * 4, S | CD, "gatherIdx");
                b.uniGP = mk(64, GPUBufferUsage.UNIFORM | CD, "gruParams");
                b.uniGG = mk(16, GPUBufferUsage.UNIFORM | CD, "gatherParams");
                const pipe = async (name, code) => {
                    const module = await this._module(name, code);
                    return d.createComputePipeline({layout: "auto", compute: {module, entryPoint: "main"}, label: name});
                };
                this.pipes.fwd = await pipe("fwd", WGSL.fwd);
                this.pipes.gather = await pipe("gather", WGSL.gather);
                // Row-sized buffers (sequence tokens, forward cache) start small
                // and grow on demand inside the plan's row cap.
                this._ensureRows(Math.min(1024, this.rowCap), 64, false);
                this.gruReady = true;
            }

            // ---- row-sized buffers: pooled, grown on demand, never beyond rowCap ----
            // rows = sequences x longest sequence of one chunk; seqs = sequences.
            _ensureRows(rows, seqs, withBackward) {
                const H = this.H, E = this.E;
                const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
                rows = Math.max(1, Math.min(rows, this.rowCap));
                seqs = Math.max(1, Math.min(seqs, this.seqCap));
                const cap = this.rowCap;
                let grew = false;
                const want = (name, bytes, usage, capBytes) => {
                    const r = this.pool.acquire(name, bytes, usage, capBytes);
                    this.b[name] = r.buffer;
                    if (r.grew) grew = true;
                };
                want("seq", (seqs + rows) * 4, S | CD, (this.seqCap + cap) * 4);
                want("cache", rows * 5 * H * 4, S | CD | CS, cap * 5 * H * 4);
                if (withBackward) {
                    want("ga", rows * 3 * H * 4, S | CD | CS, cap * 3 * H * 4);
                    want("dhFull", rows * H * 4, S | CD | CS, cap * H * 4);
                    want("dEmb", rows * E * 4, S | CD | CS, cap * E * 4);
                    want("lossAll", rows * 4, S | CD | CS, cap * 4);
                    want("stagingT", (rows * (E + 1) + 4) * 4, GPUBufferUsage.MAP_READ | CD, (cap * (E + 1) + 4) * 4);
                    if (this.wantSecondStaging) {
                        want("stagingT2", (rows * (E + 1) + 4) * 4, GPUBufferUsage.MAP_READ | CD, (cap * (E + 1) + 4) * 4);
                    }
                }
                if (grew) this._makeRowGroups();
            }

            // Bind groups that reference row-sized buffers (rebuilt after growth).
            _makeRowGroups() {
                const d = this.device, b = this.b;
                const bg = (pipeline, buffers) => d.createBindGroup({
                    layout: pipeline.getBindGroupLayout(0),
                    entries: buffers.map((buffer, i) => ({binding: i, resource: {buffer}}))
                });
                this.groups.fwd = bg(this.pipes.fwd, [b.uniGP, b.seq, b.gw, b.cache]);
                this.groups.gather = bg(this.pipes.gather, [b.uniGG, b.idx, b.cache, b.hid]);
                if (this.bwdReady && b.ga) {
                    this.groups.scatter = bg(this.pipes.scatter, [b.uniGG, b.idx, b.dH, b.dhFull]);
                    this.groups.bwd = bg(this.pipes.bwd, [b.uniGB, b.seq, b.gw, b.cache, b.dhFull, b.ga, b.dEmb]);
                    this.groups.wgradR = bg(this.pipes.wgrad, [b.uniWR, b.ga, b.cache, b.seq, b.gw, b.gg]);
                    this.groups.wgradI = bg(this.pipes.wgrad, [b.uniWI, b.ga, b.cache, b.seq, b.gw, b.gg]);
                    this.groups.bias = bg(this.pipes.bias, [b.uniBS, b.ga, b.gg]);
                    if (this.fastReady) {
                        this.groups.logitsG = bg(this.pipes.logitsG, [b.uni, b.idx, b.cache, b.W, b.B, b.L]);
                        this.groups.dhS = bg(this.pipes.dhS, [b.uni, b.idx, b.L, b.W, b.dhFull]);
                        this.groups.goF = bg(this.pipes.goF, [b.uni, b.idx, b.cache, b.L, b.gO, b.gOB]);
                    }
                }
            }

            // f: flat model {V, E, H, emb, uW, uR, uB, rW, rR, rB, cW, cR, cB}.
            async uploadGruWeights(f) {
                if (f.V !== this.V || f.H !== this.H) throw new Error("Model size does not match this GPU engine.");
                await this._ensureGru(f.E);
                const packed = new Float32Array(this.gwLen);
                let o = 0;
                for (const name of ["emb", "uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB"]) {
                    packed.set(f[name], o);
                    o += f[name].length;
                }
                this.device.queue.writeBuffer(this.b.gw, 0, packed);
            }

            // seqs: [{tokens}] -> dispatches the forward pass (not awaited).
            runForward(seqs) {
                if (!this.gruReady) throw new Error("Call uploadGruWeights() first.");
                const B = seqs.length, H = this.H, E = this.E, V = this.V;
                if (B < 1 || B > this.seqCap) throw new GpuFailure("batch-too-large", "Batch of " + B + " sequences is outside 1.." + this.seqCap + ".");
                let maxT = 0;
                for (const s of seqs) maxT = Math.max(maxT, s.tokens.length - 1);
                if (maxT < 1 || B * maxT > this.rowCap) {
                    throw new GpuFailure("batch-too-large",
                        "Batch is too large for the GPU forward cache (" + B + " sequences x " + maxT + " steps = " +
                        (B * maxT) + " rows, this GPU plan holds " + this.rowCap + ").",
                        "Training splits large batches into chunks automatically; evaluation groups are split too.");
                }
                this._ensureRows(B * maxT, B, false);
                const arr = new Uint32Array(B + B * maxT);
                for (let i = 0; i < B; i++) {
                    const T = seqs[i].tokens.length - 1;
                    arr[i] = T;
                    for (let t = 0; t < T; t++) arr[B + i * maxT + t] = seqs[i].tokens[t];
                }
                const q = this.device.queue, b = this.b;
                q.writeBuffer(b.seq, 0, arr);
                const oUW = V * E, oUR = oUW + H * E, oUB = oUR + H * H, oRW = oUB + H, oRR = oRW + H * E,
                    oRB = oRR + H * H, oCW = oRB + H, oCR = oCW + H * E, oCB = oCR + H * H;
                q.writeBuffer(b.uniGP, 0, new Uint32Array([B, maxT, E, H, V, oUW, oUR, oUB, oRW, oRR, oRB, oCW, oCR, oCB, 0, 0]));
                const enc = this.device.createCommandEncoder();
                const pass = enc.beginComputePass();
                pass.setPipeline(this.pipes.fwd);
                pass.setBindGroup(0, this.groups.fwd);
                pass.dispatchWorkgroups(B, 1, 1);
                pass.end();
                q.submit([enc.finish()]);
                return {B, maxT, S: B * maxT * H};
            }

            // Five planes (Hs, Z, R, N, RH), each B*maxT*H floats.
            async readCache(dims) {
                return this._readBuffer(this.b.cache, 5 * dims.S * 4);
            }

            // Forward + output layer for a training mini-batch with NO hidden-state
            // round trip. seqs: [{tokens, targetMask}]. Returns outputLayerBatch's
            // result plus `dims` (for readCache).
            async forwardOutput(seqs, opts) {
                const dims = this.runForward(seqs);
                const idx = [], tg = [];
                for (let i = 0; i < seqs.length; i++) {
                    const tokens = seqs[i].tokens, mask = seqs[i].targetMask, T = tokens.length - 1;
                    for (let t = 0; t < T; t++) {
                        if (mask && mask[t] !== 1) continue;
                        idx.push(i * dims.maxT + t);
                        tg.push(tokens[t + 1]);
                    }
                }
                const res = await this.outputLayerBatch(null, Uint32Array.from(tg), {
                    sumSquares: !!(opts && opts.sumSquares), gather: {idx: Uint32Array.from(idx)}
                });
                res.dims = dims;
                return res;
            }

            // Evaluation of whole sequences on the GPU (forward + scores). Rows are
            // returned in sequence order; owner[r] / tpos[r] say where each came from.
            async evalSequences(seqs, opts) {
                const wantRank = !!(opts && opts.rank);
                const V = this.V, H = this.H, d = this.device, b = this.b, P = this.maxPositions;
                const countOf = s => {
                    if (Number.isInteger(s.targetCount)) return s.targetCount;
                    let c = 0;
                    for (let t = 0; t < s.tokens.length - 1; t++) if (!s.targetMask || s.targetMask[t] === 1) c++;
                    return c;
                };
                let total = 0;
                for (const s of seqs) total += countOf(s);
                const lossPerRow = new Float32Array(total);
                const rank = wantRank ? new Uint32Array(total) : null;
                const owner = new Int32Array(total), tpos = new Int32Array(total);
                let r0 = 0, i = 0;
                while (i < seqs.length) {
                    let j = i, rows = 0, maxT = 0;
                    while (j < seqs.length) {
                        const cnt = countOf(seqs[j]);
                        const nmax = Math.max(maxT, seqs[j].tokens.length - 1);
                        if (j > i && (rows + cnt > P || (j - i + 1) > this.seqCap || (j - i + 1) * nmax > this.rowCap)) break;
                        rows += cnt;
                        maxT = nmax;
                        j++;
                    }
                    const group = seqs.slice(i, j);
                    if (rows > P) throw new Error("A single sequence has more scored positions than one GPU pass can hold.");
                    const dims = this.runForward(group);
                    if (rows > 0) {
                        const idx = new Uint32Array(rows), tg = new Uint32Array(rows);
                        let r = 0;
                        for (let k = 0; k < group.length; k++) {
                            const tokens = group[k].tokens, mask = group[k].targetMask, T = tokens.length - 1;
                            for (let t = 0; t < T; t++) {
                                if (mask && mask[t] !== 1) continue;
                                idx[r] = k * dims.maxT + t;
                                tg[r] = tokens[t + 1];
                                owner[r0 + r] = i + k;
                                tpos[r0 + r] = t;
                                r++;
                            }
                        }
                        d.queue.writeBuffer(b.idx, 0, idx);
                        d.queue.writeBuffer(b.uniGG, 0, new Uint32Array([rows, H, 0, 0]));
                        d.queue.writeBuffer(b.tgt, 0, tg);
                        d.queue.writeBuffer(b.uni, 0, new Uint32Array([rows, V, H, 0]));
                        const enc = d.createCommandEncoder();
                        const run = (name, x, y) => {
                            const pass = enc.beginComputePass();
                            pass.setPipeline(this.pipes[name]);
                            pass.setBindGroup(0, this.groups[name]);
                            pass.dispatchWorkgroups(x, y || 1, 1);
                            pass.end();
                        };
                        run("gather", Math.ceil(rows * H / 64), 1);
                        run("logits", Math.ceil(V / 16), Math.ceil(rows / 16));
                        run("eval", rows, 1);
                        enc.copyBufferToBuffer(b.loss, 0, this.stagingE, 0, rows * 4);
                        if (wantRank) enc.copyBufferToBuffer(b.rank, 0, this.stagingE, rows * 4, rows * 4);
                        d.queue.submit([enc.finish()]);
                        const n = wantRank ? 2 * rows : rows;
                        await this.stagingE.mapAsync(GPUMapMode.READ, 0, n * 4);
                        const raw = this.stagingE.getMappedRange(0, n * 4).slice(0);
                        this.stagingE.unmap();
                        lossPerRow.set(new Float32Array(raw, 0, rows), r0);
                        if (wantRank) rank.set(new Uint32Array(raw, rows * 4, rows), r0);
                        r0 += rows;
                    }
                    i = j;
                }
                if (this.errors.length) throw new Error("WebGPU reported errors:\n" + this.errors.join("\n"));
                return {lossPerRow, rank, owner, tpos};
            }


            // ---------------- stage 6: GRU backward + GRU Adam on the GPU ----------------
            // Dense GRU parameter layout (same order as the forward weights, minus
            // the embeddings): uW uR uB rW rR rB cW cR cB.
            _denseLayout() {
                const H = this.H, E = this.E;
                const dUW = 0, dUR = dUW + H * E, dUB = dUR + H * H, dRW = dUB + H, dRR = dRW + H * E,
                    dRB = dRR + H * H, dCW = dRB + H, dCR = dCW + H * E, dCB = dCR + H * H, D = dCB + H;
                return {dUW, dUR, dUB, dRW, dRR, dRB, dCW, dCR, dCB, D};
            }

            async _ensureBackward() {
                if (this.bwdReady) return;
                if (!this.gruReady) throw new Error("Call uploadGruWeights() first.");
                this.device.pushErrorScope("validation");
                let failure = null;
                try {
                    await this._buildBackward();
                } catch (error) {
                    failure = error;
                }
                const scoped = await this.device.popErrorScope();
                if (failure || scoped) {
                    this.bwdReady = false;
                    throw failure || new Error("GPU backward setup failed: " + scoped.message);
                }
            }

            async _buildBackward() {
                const d = this.device, V = this.V, H = this.H, E = this.E;
                const lay = this._denseLayout();
                this.lay = lay;
                const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
                const mk = (size, usage, label) => d.createBuffer({size: Math.max(16, Math.ceil(size / 4) * 4), usage, label});
                const b = this.b;
                b.gg = mk(lay.D * 4, S | CD | CS, "gruGrad");
                b.mG = mk(lay.D * 4, S | CD | CS, "gruAdamM");
                b.vG = mk(lay.D * 4, S | CD | CS, "gruAdamV");
                b.uniGB = mk(48, GPUBufferUsage.UNIFORM | CD, "bwdParams");
                b.uniWR = mk(48, GPUBufferUsage.UNIFORM | CD, "wgradRecParams");
                b.uniWI = mk(48, GPUBufferUsage.UNIFORM | CD, "wgradInParams");
                b.uniBS = mk(32, GPUBufferUsage.UNIFORM | CD, "biasParams");
                b.uniSG = mk(16, GPUBufferUsage.UNIFORM | CD, "sumsqGruParams");
                b.uniAG = mk(48, GPUBufferUsage.UNIFORM | CD, "adamGruParams");

                const pipe = async (name, code) => {
                    const module = await this._module(name, code);
                    return d.createComputePipeline({layout: "auto", compute: {module, entryPoint: "main"}, label: name});
                };
                this.pipes.scatter = await pipe("scatter", WGSL.scatter);
                this.pipes.bwd = await pipe("bwd", WGSL.bwd);
                this.pipes.wgrad = await pipe("wgrad", WGSL.wgrad);
                this.pipes.bias = await pipe("bias", WGSL.bias);
                this.pipes.sumsqr = await pipe("sumsqr", WGSL.sumsqr);
                const bg = (pipeline, buffers) => d.createBindGroup({
                    layout: pipeline.getBindGroupLayout(0),
                    entries: buffers.map((buffer, i) => ({binding: i, resource: {buffer}}))
                });
                this.groups.sumsqr = bg(this.pipes.sumsqr, [b.uniSG, b.gg, b.sumsq]);
                this.groups.adamG = bg(this.pipes.adam, [b.uniAG, b.gw, b.gg, b.mG, b.vG]);
                {
                    const enc = d.createCommandEncoder();
                    for (const k of ["gg", "mG", "vG"]) enc.clearBuffer(b[k]);
                    d.queue.submit([enc.finish()]);
                }
                this.bwdReady = true;
                // Backward row buffers (gate gradients, dh, embedding rows, staging).
                this._ensureRows(Math.min(1024, this.rowCap), 64, true);
            }

            // adam: the training state's Adam object (m / v keyed by parameter
            // name). Packs the dense GRU moments onto the GPU.
            async uploadGruAdamState(adam) {
                await this._ensureBackward();
                const lay = this.lay, q = this.device.queue, b = this.b;
                const pack = which => {
                    const out = new Float32Array(lay.D);
                    let o = 0;
                    for (const name of ["uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB"]) {
                        out.set(adam[which][name], o);
                        o += adam[which][name].length;
                    }
                    return out;
                };
                q.writeBuffer(b.mG, 0, pack("m"));
                q.writeBuffer(b.vG, 0, pack("v"));
            }

            clearAllGradients() {
                const enc = this.device.createCommandEncoder();
                enc.clearBuffer(this.b.gO);
                enc.clearBuffer(this.b.gOB);
                if (this.bwdReady) enc.clearBuffer(this.b.gg);
                this.device.queue.submit([enc.finish()]);
            }

            // Writes embedding rows (CPU master copy) into the GPU weight buffer.
            writeEmbeddingRows(emb, rows) {
                const E = this.E, q = this.device.queue, gw = this.b.gw;
                if (rows.length * 4 > this.V) {
                    q.writeBuffer(gw, 0, new Float32Array(emb.subarray(0, this.V * E)));
                    return;
                }
                for (let k = 0; k < rows.length; k++) {
                    const o = rows[k] * E;
                    q.writeBuffer(gw, o * 4, new Float32Array(emb.subarray(o, o + E)));
                }
            }

            // h: same fields as adamStepOutput. Updates all dense GRU parameters.
            adamStepGru(h) {
                const d = this.device, b = this.b;
                const ab = new ArrayBuffer(48);
                const u = new Uint32Array(ab), f = new Float32Array(ab);
                u[0] = this.lay.D;
                f[1] = h.factor; f[2] = h.stepSize; f[3] = h.invC2;
                f[4] = h.b1; f[5] = h.omb1; f[6] = h.b2; f[7] = h.omb2;
                f[8] = h.eps;
                u[9] = this.V * this.E;
                d.queue.writeBuffer(b.uniAG, 0, ab);
                const enc = d.createCommandEncoder();
                const pass = enc.beginComputePass();
                pass.setPipeline(this.pipes.adam);
                pass.setBindGroup(0, this.groups.adamG);
                pass.dispatchWorkgroups(Math.ceil(this.lay.D / 256), 1, 1);
                pass.end();
                d.queue.submit([enc.finish()]);
            }

            // GRU weights + Adam moments back to the CPU (dense layout, Float32).
            async readGruState() {
                const lay = this.lay, E = this.E, V = this.V;
                const all = await this._readBuffer(this.b.gw, this.gwLen * 4);
                return {
                    dense: all.subarray(V * E, V * E + lay.D),
                    m: await this._readBuffer(this.b.mG, lay.D * 4),
                    v: await this._readBuffer(this.b.vG, lay.D * 4)
                };
            }

            // ---------------- chunked GPU training batch ----------------
            // Splits a batch into chunks that fit the GPU (rows = sequences x longest
            // sequence in the chunk, capped by the memory plan and optional
            // opts.maxChunkRows / maxChunkSequences). By default the sequences are
            // ordered longest-first so chunks hold similar lengths and carry little
            // padding; opts.sortByLength === false keeps the given order.
            // The summed gradients do not depend on how the batch is split.
            // Turns the padding options into a concrete overhead for this batch.
            //   paddingPolicy  "off" (default for direct calls: Engine 9/10 behaviour),
            //                  "auto" (the tuner decides), "aggressive" (split a lot),
            //                  or a number = chunkOverheadRows
            //   chunkOverheadRows  explicit number (>= 0) overrides the policy
            //   maxChunksPerBatch  upper limit for padding-driven splitting (default 8)
            // Padding-aware splitting needs the length-sorted order and chunking.
            _resolvePadding(opts) {
                const o = opts || {};
                if (o.sortByLength === false || o.allowChunking === false) return o;
                let pol = o.paddingPolicy;
                if (typeof pol === "number") { o.chunkOverheadRows = pol; pol = "fixed"; }
                if (Number.isFinite(o.chunkOverheadRows) && o.chunkOverheadRows >= 0) {
                    return {...o, _pad: {name: "fixed-" + o.chunkOverheadRows, counted: false}};
                }
                if (pol === "aggressive") {
                    return {...o, chunkOverheadRows: 256, maxChunksPerBatch: o.maxChunksPerBatch || 16,
                        _pad: {name: "aggressive", counted: false}};
                }
                if (pol === "auto") {
                    if (!this.padTuner) {
                        const key = this.V + "x" + this.H + "x" + (this.E || 0);
                        if (!PADDING_TUNERS.has(key)) PADDING_TUNERS.set(key, new PaddingTuner(DEFAULT_PADDING_CANDIDATES, o.paddingTuner));
                        this.padTuner = PADDING_TUNERS.get(key);
                    }
                    const item = this.padTuner.pick();
                    return {...o, chunkOverheadRows: item.c.overheadRows, _pad: {name: item.c.name, counted: item.counted}};
                }
                return o;
            }

            planChunks(seqs, opts) {
                const o = this._resolvePadding(opts);
                const plan = MyAIGPU.planChunksFor(this, seqs, o);
                plan.policyName = o._pad ? o._pad.name : null;
                plan.policyCounted = !!(o._pad && o._pad.counted);
                return plan;
            }

            // Called when a batch finished: feeds the tuner and the padding statistics.
            _noteBatch(plan, ms) {
                this.stats.baselineRows = (this.stats.baselineRows || 0) + (plan.baselineRows || plan.rows);
                this.stats.baselineChunks = (this.stats.baselineChunks || 0) + (plan.baselineChunks || plan.chunks.length);
                if (this.padTuner) {
                    if (plan.policyCounted) this.padTuner.record(plan.policyName, ms, plan.realTokens);
                    else this.padTuner.noteBatch();
                }
            }

            // Optimal split of a LENGTH-SORTED (longest first) list into consecutive
            // chunks. A chunk of n sequences costs overheadRows + n * (its longest
            // length); this minimises the total exactly (dynamic programming over
            // every possible cut, O(n^2) at worst), subject to the chunk caps. If the
            // optimum has more than maxChunks chunks the overhead is doubled until it
            // does not. Returns [[start, end), ...] over the sorted list.
            static partitionByPadding(lens, seqLimit, rowLimit, overheadRows, maxChunks) {
                const n = lens.length;
                const solve = F => {
                    const best = new Float64Array(n + 1).fill(Infinity);
                    const from = new Int32Array(n + 1).fill(-1);
                    const used = new Int32Array(n + 1);          // chunks in the best plan so far
                    best[0] = 0;
                    for (let j = 1; j <= n; j++) {
                        // chunk = [i, j): longest first, so its height is lens[i]; growing
                        // the chunk only raises the height and the count, so stop at a cap.
                        for (let i = j - 1; i >= 0; i--) {
                            const cnt = j - i, T = lens[i];
                            if (cnt > seqLimit || cnt * T > rowLimit) break;
                            const cost = best[i] + F + cnt * T;
                            // equal cost: prefer fewer chunks (matters when the overhead is 0)
                            if (cost < best[j] || (cost === best[j] && used[i] + 1 < used[j])) {
                                best[j] = cost; from[j] = i; used[j] = used[i] + 1;
                            }
                        }
                    }
                    const ranges = [];
                    for (let j = n; j > 0; j = from[j]) ranges.push([from[j], j]);
                    ranges.reverse();
                    return ranges;
                };
                let F = Math.max(0, overheadRows);
                let ranges = solve(F);
                for (let guard = 0; ranges.length > maxChunks && guard < 40; guard++) {
                    F = Math.max(F * 2, 1);
                    ranges = solve(F);
                }
                return ranges;
            }

            // The planning itself needs only the two caps, so it also runs without a device.
            static planChunksFor(caps, seqs, opts) {
                const o = opts || {};
                const B = seqs.length;
                const lens = new Array(B);
                let real = 0;
                for (let i = 0; i < B; i++) { lens[i] = seqs[i].tokens.length - 1; real += lens[i]; }
                let seqLimit = caps.seqCap, rowLimit = caps.rowCap;
                if (o.maxChunkSequences > 0) seqLimit = Math.min(seqLimit, Math.floor(o.maxChunkSequences));
                if (o.maxChunkRows > 0) rowLimit = Math.min(rowLimit, Math.floor(o.maxChunkRows));
                for (let i = 0; i < B; i++) {
                    if (lens[i] < 1) throw new GpuFailure("validation", "Sequence " + i + " has no input steps.");
                    if (lens[i] > rowLimit) {
                        throw new GpuFailure("sequence-too-long",
                            "A sequence of " + lens[i] + " steps does not fit one GPU chunk (" + rowLimit + " rows).",
                            "Raise gpuMemoryBudgetMB or shorten the sequence.");
                    }
                }
                const order = new Array(B);
                for (let i = 0; i < B; i++) order[i] = i;
                const sorted = o.sortByLength !== false;
                if (sorted) order.sort((a, c) => (lens[c] - lens[a]) || (a - c));

                // What memory alone would force (longest-first greedy fill).
                const greedy = () => {
                    const out = [];
                    let cur = null;
                    for (let k = 0; k < B; k++) {
                        const T = lens[order[k]];
                        if (cur) {
                            const maxT = Math.max(cur.maxT, T);
                            if (cur.end - cur.start + 1 <= seqLimit && (cur.end - cur.start + 1) * maxT <= rowLimit) {
                                cur.end = k + 1;
                                cur.maxT = maxT;
                                continue;
                            }
                            out.push(cur);
                        }
                        cur = {start: k, end: k + 1, maxT: T};
                    }
                    out.push(cur);
                    return out;
                };
                let spans = greedy();
                let baselineRows = 0;
                for (const c of spans) baselineRows += (c.end - c.start) * c.maxT;
                const baselineChunks = spans.length;

                // Padding-aware sub-batching (exact: only changes how the same
                // sequences are grouped, never which gradients are summed).
                const F = o.chunkOverheadRows;
                if (sorted && Number.isFinite(F) && F >= 0 && o.allowChunking !== false && B > 1) {
                    const sortedLens = order.map(i => lens[i]);
                    const maxChunks = Math.max(1, Math.floor(o.maxChunksPerBatch || 8));
                    const ranges = MyAIGPU.partitionByPadding(sortedLens, seqLimit, rowLimit, F, maxChunks);
                    const cand = ranges.map(([a, b]) => ({start: a, end: b, maxT: sortedLens[a]}));
                    let rows = 0;
                    for (const c of cand) rows += (c.end - c.start) * c.maxT;
                    // Use it only if it is better under the same cost model.
                    if (cand.length * F + rows < baselineChunks * F + baselineRows) spans = cand;
                }

                const chunks = spans.map(c => ({order: order.slice(c.start, c.end), maxT: c.maxT}));
                if (o.allowChunking === false && chunks.length > 1) {
                    throw new GpuFailure("batch-too-large",
                        "The batch needs " + chunks.length + " GPU chunks but chunking is switched off.",
                        "Set gpuChunking back to true.");
                }

                let maxRows = 1, maxSeqs = 1, rows = 0;
                for (const c of chunks) {
                    c.sequences = c.order.length;
                    c.rows = c.sequences * c.maxT;
                    maxRows = Math.max(maxRows, c.rows);
                    maxSeqs = Math.max(maxSeqs, c.sequences);
                    rows += c.rows;
                }
                return {chunks, maxRows, maxSeqs, rows, realTokens: real,
                    paddingRatio: rows > 0 ? 1 - real / rows : 0,
                    baselineRows, baselineChunks,
                    baselinePaddingRatio: baselineRows > 0 ? 1 - real / baselineRows : 0};
            }

            // One chunk through forward, output layer, BPTT and the weight-gradient
            // kernels. Gradients are ADDED to gO / gOB / gg (nothing is applied).
            // `last` also computes the two gradient sums of squares: they describe
            // the accumulated gradient, so they are only needed after the last chunk.
            async _runChunk(seqs, last, opts) {
                const V = this.V, H = this.H, E = this.E, d = this.device, b = this.b, P = this.maxPositions;
                const B = seqs.length, lay = this.lay;
                const bptt = Math.max(1, Math.floor((opts && opts.bptt) || 1));

                let M = 0;
                for (const s of seqs) {
                    const T = s.tokens.length - 1;
                    for (let t = 0; t < T; t++) if (!s.targetMask || s.targetMask[t] === 1) M++;
                }
                if (M < 1) throw new GpuFailure("validation", "A chunk has no scored positions.");

                const dims = this.runForward(seqs);              // submitted, not awaited
                const SR = dims.B * dims.maxT, S = dims.S;
                const idx = new Uint32Array(M), tg = new Uint32Array(M);
                let r = 0;
                for (let i = 0; i < B; i++) {
                    const tokens = seqs[i].tokens, mask = seqs[i].targetMask, T = tokens.length - 1;
                    for (let t = 0; t < T; t++) {
                        if (mask && mask[t] !== 1) continue;
                        idx[r] = i * dims.maxT + t;
                        tg[r] = tokens[t + 1];
                        r++;
                    }
                }

                // Per-chunk buffers that kernels only partly write start at zero.
                {
                    const enc = d.createCommandEncoder();
                    enc.clearBuffer(b.ga, 0, 3 * S * 4);
                    enc.clearBuffer(b.dEmb, 0, SR * E * 4);
                    enc.clearBuffer(b.dhFull, 0, S * 4);
                    d.queue.submit([enc.finish()]);
                }

                const runIn = (enc, name, group, x, y, z) => {
                    const pass = enc.beginComputePass();
                    pass.setPipeline(this.pipes[name]);
                    pass.setBindGroup(0, this.groups[group]);
                    pass.dispatchWorkgroups(x, y || 1, z || 1);
                    pass.end();
                };

                // Output layer (loss, dH, output gradients), sub-chunked by P rows.
                for (let start = 0; start < M; start += P) {
                    const m = Math.min(P, M - start);
                    d.queue.writeBuffer(b.idx, 0, idx.subarray(start, start + m));
                    d.queue.writeBuffer(b.uniGG, 0, new Uint32Array([m, H, 0, 0]));
                    d.queue.writeBuffer(b.tgt, 0, tg.subarray(start, start + m));
                    d.queue.writeBuffer(b.uni, 0, new Uint32Array([m, V, H, 0]));
                    const enc = d.createCommandEncoder();
                    runIn(enc, "gather", "gather", Math.ceil(m * H / 64));
                    runIn(enc, "logits", "logits", Math.ceil(V / 16), Math.ceil(m / 16));
                    runIn(enc, "softmax", "softmax", m);
                    runIn(enc, "dh", "dh", Math.ceil(H / 16), Math.ceil(m / 16));
                    runIn(enc, "scatter", "scatter", Math.ceil(m * H / 64));
                    runIn(enc, "go", "go", Math.ceil(H / 16), Math.ceil(V / 16));
                    runIn(enc, "gob", "gob", Math.ceil(V / 64));
                    enc.copyBufferToBuffer(b.loss, 0, b.lossAll, start * 4, m * 4);
                    d.queue.submit([enc.finish()]);
                }

                const q = d.queue;
                q.writeBuffer(b.uniGB, 0, new Uint32Array([dims.B, dims.maxT, E, H, bptt,
                    V * E + lay.dUW, V * E + lay.dUR, V * E + lay.dRW, V * E + lay.dRR,
                    V * E + lay.dCW, V * E + lay.dCR, 0]));
                q.writeBuffer(b.uniWR, 0, new Uint32Array([SR, H, H, dims.maxT, H, E, S, 0,
                    lay.dUR, lay.dRR, lay.dCR, dims.B]));
                q.writeBuffer(b.uniWI, 0, new Uint32Array([SR, H, E, dims.maxT, H, E, S, 1,
                    lay.dUW, lay.dRW, lay.dCW, dims.B]));
                q.writeBuffer(b.uniBS, 0, new Uint32Array([SR, H, S, lay.dUB, lay.dRB, lay.dCB, 0, 0]));
                q.writeBuffer(b.uniSG, 0, new Uint32Array([lay.D, 1, 0, 0]));
                q.writeBuffer(b.uni, 0, new Uint32Array([M, V, H, 0]));

                const enc = d.createCommandEncoder();
                if (last) runIn(enc, "sumsq", "sumsq", 1);                // output-layer norm -> slot 0
                runIn(enc, "bwd", "bwd", dims.B);
                runIn(enc, "wgrad", "wgradR", Math.ceil(H / 16), Math.ceil(H / 16), 3);
                runIn(enc, "wgrad", "wgradI", Math.ceil(E / 16), Math.ceil(H / 16), 3);
                runIn(enc, "bias", "bias", Math.ceil(3 * H / 64));
                if (last) runIn(enc, "sumsqr", "sumsqr", 1);              // GRU norm -> slot 1
                enc.copyBufferToBuffer(b.lossAll, 0, b.stagingT, 0, M * 4);
                if (last) enc.copyBufferToBuffer(b.sumsq, 0, b.stagingT, M * 4, 8);
                enc.copyBufferToBuffer(b.dEmb, 0, b.stagingT, (M + 2) * 4, SR * E * 4);
                q.submit([enc.finish()]);

                const readN = M + 2 + SR * E;
                await b.stagingT.mapAsync(GPUMapMode.READ, 0, readN * 4);
                const mapped = new Float32Array(b.stagingT.getMappedRange(0, readN * 4).slice(0));
                b.stagingT.unmap();
                this.pool.flushGraveyard();
                if (this.errors.length) {
                    throw new GpuFailure("validation", "WebGPU reported errors: " + this.errors.join(" | "));
                }
                if (this.deviceLost) {
                    throw new GpuFailure("device-lost", "The GPU device was lost: " + (this.deviceLost.message || this.deviceLost.reason));
                }

                return {
                    M, dims,
                    lossPerRow: mapped.slice(0, M),
                    sumSqOut: last ? mapped[M] : null,
                    sumSqGru: last ? mapped[M + 1] : null,
                    dEmb: mapped.subarray(M + 2)
                };
            }

            // The whole training mini-batch on the GPU, split into as many chunks as
            // the memory plan needs. Per chunk: GRU forward, output layer, truncated
            // BPTT, all GRU weight gradients. Gradients ACCUMULATE across chunks in
            // gO / gOB / gg; NOTHING is applied (one optimizer step per batch is the
            // caller's job). Per-position embedding gradients are handed to
            // opts.onChunk({order, maxT, dEmb}) as each chunk finishes (order[k] = the
            // original index of the k-th sequence of the chunk).
            // Returns {M, seqLoss[B] (sum of row losses per original sequence),
            //          sumSqOut, sumSqGru, plan, chunks, single?, debug?}.
            // seqs: [{tokens, targetMask}]; opts: {bptt, debug, maxChunkRows,
            // maxChunkSequences, sortByLength, allowChunking, onChunk}
            async _trainBatchLegacy(seqs, opts) {
                if (!this.weightsLoaded) throw new GpuFailure("validation", "Call uploadOutputWeights() first.");
                if (!this.gruReady) throw new GpuFailure("validation", "Call uploadGruWeights() first.");
                await this._ensureBackward();
                const o = opts || {};
                const V = this.V, H = this.H, E = this.E;
                const B = seqs.length;
                if (B < 1) throw new GpuFailure("validation", "Empty batch.");

                const t0 = now();
                const plan = this.planChunks(seqs, o);
                this._ensureRows(plan.maxRows, plan.maxSeqs, true);

                const seqLoss = new Float64Array(B);
                let M = 0, sumSqOut = 0, sumSqGru = 0, single = null, lastDims = null;
                const chunkInfo = [];

                for (let c = 0; c < plan.chunks.length; c++) {
                    const chunk = plan.chunks[c];
                    const last = c === plan.chunks.length - 1;
                    const chunkSeqs = chunk.order.map(i => seqs[i]);
                    const tc = now();
                    const res = await this._runChunk(chunkSeqs, last, o);
                    lastDims = res.dims;

                    let r = 0;
                    for (let k = 0; k < chunkSeqs.length; k++) {
                        const s = chunkSeqs[k], T = s.tokens.length - 1;
                        let sum = 0;
                        for (let t = 0; t < T; t++) {
                            if (!s.targetMask || s.targetMask[t] === 1) sum += res.lossPerRow[r++];
                        }
                        seqLoss[chunk.order[k]] += sum;
                    }
                    M += res.M;
                    if (last) { sumSqOut = res.sumSqOut; sumSqGru = res.sumSqGru; }
                    if (plan.chunks.length === 1) single = {dEmb: res.dEmb, lossPerRow: res.lossPerRow, dims: res.dims};
                    if (o.onChunk) o.onChunk({order: chunk.order, maxT: res.dims.maxT, dEmb: res.dEmb, sequences: chunkSeqs});
                    chunkInfo.push({sequences: chunk.sequences, maxT: chunk.maxT, rows: chunk.rows, scored: res.M,
                        ms: +(now() - tc).toFixed(2)});
                }

                if (!Number.isFinite(sumSqOut) || !Number.isFinite(sumSqGru)) {
                    throw new GpuFailure("non-finite", "The GPU gradient norm is not finite (NaN or Infinity).");
                }
                for (let i = 0; i < B; i++) {
                    if (!Number.isFinite(seqLoss[i])) throw new GpuFailure("non-finite", "The GPU loss is not finite (NaN or Infinity).");
                }

                const ms = now() - t0;
                this.stats.batches++;
                this.stats.chunks += plan.chunks.length;
                this.stats.rows += plan.rows;
                this.stats.realTokens += plan.realTokens;
                this.stats.chunkMs += ms;
                this.stats.maxChunksInBatch = Math.max(this.stats.maxChunksInBatch, plan.chunks.length);
                this._noteBatch(plan, ms);
                this.lastBatch = {sequences: B, chunks: chunkInfo, rows: plan.rows, realTokens: plan.realTokens,
                    paddingRatio: +plan.paddingRatio.toFixed(4), baselinePaddingRatio: +(plan.baselinePaddingRatio || 0).toFixed(4),
                    policy: plan.policyName || "off", ms: +ms.toFixed(2)};

                const res = {M, seqLoss, sumSqOut, sumSqGru, plan: this.lastBatch, chunks: plan.chunks.length,
                    dims: lastDims, single};
                if (o.debug) {
                    const lay = this.lay, b = this.b, S = lastDims.S;
                    res.debug = {
                        gg: await this._readBuffer(b.gg, lay.D * 4),
                        gO: await this._readBuffer(b.gO, V * H * 4),
                        gOB: await this._readBuffer(b.gOB, V * 4)
                    };
                    if (plan.chunks.length === 1) {
                        res.debug.dhFull = await this._readBuffer(b.dhFull, S * 4);
                        res.debug.ga = await this._readBuffer(b.ga, 3 * S * 4);
                    }
                }
                return res;
            }

            // ---------------- Engine 10: prepared batches, fused kernels, pipelining ----------------

            // Plan + packed upload arrays for one batch. Pure CPU work on typed
            // arrays: it can run while the GPU is busy (see opts.idleWork) and be
            // kept when the same batch comes back (length-bucketed layout).
            prepareBatch(seqs, opts) {
                const plan = this.planChunks(seqs, opts);
                const chunks = new Array(plan.chunks.length);
                let bytes = 0;
                for (let c = 0; c < chunks.length; c++) {
                    chunks[c] = packChunk(seqs, plan.chunks[c].order, plan.chunks[c].maxT);
                    bytes += chunks[c].bytes;
                }
                return {source: seqs, B: seqs.length, plan, chunks, bytes};
            }

            // Builds the fused kernels the first time they are wanted. Errors are
            // caught by the caller, so a browser that rejects them just keeps the
            // Engine 9 kernels.
            async _ensureFast() {
                if (this.fastReady) return;
                await this._ensureBackward();
                const d = this.device;
                d.pushErrorScope("validation");
                let failure = null;
                try {
                    const pipe = async (name, code) => {
                        const module = await this._module(name, code);
                        return d.createComputePipeline({layout: "auto", compute: {module, entryPoint: "main"}, label: name});
                    };
                    this.pipes.logitsG = await pipe("logitsG", WGSL.logitsG);
                    this.pipes.dhS = await pipe("dhS", WGSL.dhS);
                    this.pipes.goF = await pipe("goF", WGSL.goF);
                    this.fastReady = true;
                    this._makeRowGroups();
                } catch (error) {
                    failure = error;
                }
                const scoped = await d.popErrorScope();
                if (failure || scoped) {
                    this.fastReady = false;
                    throw failure || new Error("GPU fused-kernel setup failed: " + scoped.message);
                }
            }

            _forwardParams(B, maxT) {
                const V = this.V, H = this.H, E = this.E;
                const oUW = V * E, oUR = oUW + H * E, oUB = oUR + H * H, oRW = oUB + H, oRR = oRW + H * E,
                    oRB = oRR + H * H, oCW = oRB + H, oCR = oCW + H * E, oCB = oCR + H * H;
                return new Uint32Array([B, maxT, E, H, V, oUW, oUR, oUB, oRW, oRR, oRB, oCW, oCR, oCB, 0, 0]);
            }

            // Encodes and submits ONE chunk (forward, output layer, BPTT, weight
            // gradients, read-back copy) and returns without waiting. cp = a packed
            // chunk from prepareBatch. o: {bptt, fused, slot}; slot picks which of
            // the two staging buffers receives the read-back, so the previous
            // chunk's results can still be read while this one runs.
            // In the common case (all scored rows fit one output-layer block) this is
            // ONE command buffer and one compute pass per phase; larger chunks
            // submit one block at a time exactly like Engine 9.
            _submitChunk(cp, last, o) {
                const V = this.V, H = this.H, E = this.E, d = this.device, b = this.b, P = this.maxPositions, lay = this.lay;
                const q = d.queue;
                const B = cp.B, maxT = cp.maxT, M = cp.M, SR = B * maxT, S = SR * H;
                const bptt = Math.max(1, Math.floor((o && o.bptt) || 1));
                const fused = !!(o && o.fused);
                const stage = (o && o.slot) ? b.stagingT2 : b.stagingT;

                q.writeBuffer(b.seq, 0, cp.arr);
                q.writeBuffer(b.uniGP, 0, this._forwardParams(B, maxT));
                q.writeBuffer(b.uniGB, 0, new Uint32Array([B, maxT, E, H, bptt,
                    V * E + lay.dUW, V * E + lay.dUR, V * E + lay.dRW, V * E + lay.dRR,
                    V * E + lay.dCW, V * E + lay.dCR, 0]));
                q.writeBuffer(b.uniWR, 0, new Uint32Array([SR, H, H, maxT, H, E, S, 0,
                    lay.dUR, lay.dRR, lay.dCR, B]));
                q.writeBuffer(b.uniWI, 0, new Uint32Array([SR, H, E, maxT, H, E, S, 1,
                    lay.dUW, lay.dRW, lay.dCW, B]));
                q.writeBuffer(b.uniBS, 0, new Uint32Array([SR, H, S, lay.dUB, lay.dRB, lay.dCB, 0, 0]));
                q.writeBuffer(b.uniSG, 0, new Uint32Array([lay.D, 1, 0, 0]));

                const subs = Math.ceil(M / P);
                for (let s = 0; s < subs; s++) {
                    const start = s * P, m = Math.min(P, M - start);
                    q.writeBuffer(b.idx, 0, cp.idx.subarray(start, start + m));
                    q.writeBuffer(b.tgt, 0, cp.tg.subarray(start, start + m));
                    q.writeBuffer(b.uni, 0, new Uint32Array([m, V, H, 0]));
                    if (!fused) q.writeBuffer(b.uniGG, 0, new Uint32Array([m, H, 0, 0]));

                    const enc = d.createCommandEncoder();
                    if (s === 0) {
                        // Per-chunk buffers that kernels only partly write start at zero.
                        enc.clearBuffer(b.ga, 0, 3 * S * 4);
                        enc.clearBuffer(b.dEmb, 0, SR * E * 4);
                        enc.clearBuffer(b.dhFull, 0, S * 4);
                    }
                    let pass = enc.beginComputePass();
                    const run = (name, group, x, y, z) => {
                        pass.setPipeline(this.pipes[name]);
                        pass.setBindGroup(0, this.groups[group]);
                        pass.dispatchWorkgroups(x, y || 1, z || 1);
                    };
                    if (s === 0) run("fwd", "fwd", B);
                    if (fused) {
                        run("logitsG", "logitsG", Math.ceil(V / 16), Math.ceil(m / 16));
                        run("softmax", "softmax", m);
                        run("dhS", "dhS", Math.ceil(H / 16), Math.ceil(m / 16));
                        run("goF", "goF", Math.ceil(H / 16), Math.ceil(V / 16));
                    } else {
                        run("gather", "gather", Math.ceil(m * H / 64));
                        run("logits", "logits", Math.ceil(V / 16), Math.ceil(m / 16));
                        run("softmax", "softmax", m);
                        run("dh", "dh", Math.ceil(H / 16), Math.ceil(m / 16));
                        run("scatter", "scatter", Math.ceil(m * H / 64));
                        run("go", "go", Math.ceil(H / 16), Math.ceil(V / 16));
                        run("gob", "gob", Math.ceil(V / 64));
                    }
                    pass.end();
                    enc.copyBufferToBuffer(b.loss, 0, b.lossAll, start * 4, m * 4);

                    if (s === subs - 1) {
                        pass = enc.beginComputePass();
                        if (last) run("sumsq", "sumsq", 1);                 // output-layer norm -> slot 0
                        run("bwd", "bwd", B);
                        run("wgrad", "wgradR", Math.ceil(H / 16), Math.ceil(H / 16), 3);
                        run("wgrad", "wgradI", Math.ceil(E / 16), Math.ceil(H / 16), 3);
                        run("bias", "bias", Math.ceil(3 * H / 64));
                        if (last) run("sumsqr", "sumsqr", 1);               // GRU norm -> slot 1
                        pass.end();
                        enc.copyBufferToBuffer(b.lossAll, 0, stage, 0, M * 4);
                        if (last) enc.copyBufferToBuffer(b.sumsq, 0, stage, M * 4, 8);
                        enc.copyBufferToBuffer(b.dEmb, 0, stage, (M + 2) * 4, SR * E * 4);
                    }
                    q.submit([enc.finish()]);
                }
                this.stats.submits += subs;
                return {stage, bytes: (M + 2 + SR * E) * 4, M, B, maxT, SR, last};
            }

            // After a failure: wait for chunks that were already submitted and release
            // their staging buffers, so the next batch starts from a clean state.
            async _drainInflight(list) {
                for (const it of list) {
                    try {
                        await it.stage.mapAsync(GPUMapMode.READ, 0, it.bytes);
                        it.stage.unmap();
                    } catch (e) { /* the device may be gone; nothing to release */ }
                }
                list.length = 0;
            }

            // Entry point used by training. The Engine 10 path (prepared batches,
            // fused kernels, pipelined chunks) is used when `fast` is on (set once the
            // start-up check passed, or forced with opts.fast); otherwise the Engine 9
            // implementation below runs unchanged.
            async trainBatchFull(seqs, opts) {
                const o = opts || {};
                const useFast = o.fast !== undefined ? !!o.fast : !!this.fast.enabled;
                return useFast ? this._trainBatchFast(seqs, o) : this._trainBatchLegacy(seqs, o);
            }

            // Same contract as _trainBatchLegacy (see its comment) plus:
            //   opts.prep      a prepareBatch() result for exactly these `seqs`
            //   opts.fused / opts.pipeline   override the engine's verified flags
            //   opts.idleWork  called once, right after the last chunk was submitted,
            //                  i.e. while the GPU is busy: the place for CPU preparation
            //                  of the NEXT batch
            //   opts.onChunk   receives dEmb as a view into the read-back buffer: it is
            //                  only valid during the call (copy what you keep)
            //   opts.keepSingle  copy loss / dEmb into result.single for one-chunk batches
            // With pipelining, chunk k+1 is submitted before chunk k is read back, so
            // the CPU work on chunk k (embedding-gradient accumulation) overlaps the
            // GPU work on chunk k+1.
            async _trainBatchFast(seqs, o) {
                if (!this.weightsLoaded) throw new GpuFailure("validation", "Call uploadOutputWeights() first.");
                if (!this.gruReady) throw new GpuFailure("validation", "Call uploadGruWeights() first.");
                await this._ensureBackward();
                const V = this.V, H = this.H, E = this.E;
                const B = seqs.length;
                if (B < 1) throw new GpuFailure("validation", "Empty batch.");
                const fused = o.fused !== undefined ? !!o.fused : !!this.fast.fused;
                const pipeline = o.pipeline !== undefined ? !!o.pipeline : !!this.fast.pipeline;
                if (fused) await this._ensureFast();

                const t0 = now();
                let prep = o.prep, prepHit = true;
                if (!(prep && prep.source === seqs && prep.B === B)) { prep = this.prepareBatch(seqs, o); prepHit = false; }
                const plan = prep.plan, n = prep.chunks.length;
                this.wantSecondStaging = pipeline;
                this._ensureRows(plan.maxRows, plan.maxSeqs, true);

                const seqLoss = new Float64Array(B);
                let M = 0, sumSqOut = 0, sumSqGru = 0, single = null;
                const chunkInfo = [];
                const inflight = [];
                let idleDone = false;

                const consume = async item => {
                    const w0 = now();
                    await item.stage.mapAsync(GPUMapMode.READ, 0, item.bytes);
                    this.stats.waitMs += now() - w0;
                    try {
                        this.pool.flushGraveyard();
                        if (this.errors.length) {
                            throw new GpuFailure("validation", "WebGPU reported errors: " + this.errors.join(" | "));
                        }
                        if (this.deviceLost) {
                            throw new GpuFailure("device-lost", "The GPU device was lost: " + (this.deviceLost.message || this.deviceLost.reason));
                        }
                        const cp = prep.chunks[item.c];
                        const range = item.stage.getMappedRange(0, item.bytes);
                        const lossPerRow = new Float32Array(range, 0, item.M);
                        let r = 0;
                        for (let k = 0; k < cp.order.length; k++) {
                            const cnt = cp.counts[k];
                            let sum = 0;
                            for (let j = 0; j < cnt; j++) sum += lossPerRow[r++];
                            seqLoss[cp.order[k]] += sum;
                        }
                        M += item.M;
                        if (item.last) {
                            const sums = new Float32Array(range, item.M * 4, 2);
                            sumSqOut = sums[0];
                            sumSqGru = sums[1];
                        }
                        const dEmb = new Float32Array(range, (item.M + 2) * 4, item.SR * E);
                        if (n === 1 && o.keepSingle) {
                            single = {dEmb: dEmb.slice(), lossPerRow: lossPerRow.slice(),
                                dims: {B: item.B, maxT: item.maxT, S: item.SR * H}};
                        }
                        if (o.onChunk) {
                            o.onChunk({order: cp.order, maxT: cp.maxT, dEmb, sequences: cp.order.map(i => seqs[i])});
                        }
                        chunkInfo.push({sequences: cp.B, maxT: cp.maxT, rows: cp.rows, scored: item.M});
                    } finally {
                        item.stage.unmap();
                    }
                };

                try {
                    for (let c = 0; c < n; c++) {
                        const item = this._submitChunk(prep.chunks[c], c === n - 1,
                            {bptt: o.bptt, fused, slot: pipeline ? (c & 1) : 0});
                        item.c = c;
                        inflight.push(item);
                        if (c === n - 1 && o.idleWork && !idleDone) {
                            idleDone = true;
                            try { o.idleWork(); } catch (e) { /* preparation of the next batch is best effort */ }
                        }
                        while (inflight.length > (pipeline ? 1 : 0)) await consume(inflight.shift());
                    }
                    while (inflight.length) await consume(inflight.shift());
                } catch (error) {
                    await this._drainInflight(inflight);
                    throw error;
                }

                if (!Number.isFinite(sumSqOut) || !Number.isFinite(sumSqGru)) {
                    throw new GpuFailure("non-finite", "The GPU gradient norm is not finite (NaN or Infinity).");
                }
                for (let i = 0; i < B; i++) {
                    if (!Number.isFinite(seqLoss[i])) throw new GpuFailure("non-finite", "The GPU loss is not finite (NaN or Infinity).");
                }

                const ms = now() - t0;
                this.stats.batches++;
                this.stats.chunks += n;
                this.stats.rows += plan.rows;
                this.stats.realTokens += plan.realTokens;
                this.stats.chunkMs += ms;
                this.stats.maxChunksInBatch = Math.max(this.stats.maxChunksInBatch, n);
                this.stats.fastBatches++;
                if (prepHit) this.stats.prepHits++;
                if (pipeline && n > 1) this.stats.pipelinedChunks += n;
                this._noteBatch(plan, ms);
                this.lastBatch = {sequences: B, chunks: chunkInfo, rows: plan.rows, realTokens: plan.realTokens,
                    paddingRatio: +plan.paddingRatio.toFixed(4), baselinePaddingRatio: +(plan.baselinePaddingRatio || 0).toFixed(4),
                    policy: plan.policyName || "off", ms: +ms.toFixed(2), fused, pipeline, prepared: prepHit};

                const lastCp = prep.chunks[n - 1];
                const lastDims = {B: lastCp.B, maxT: lastCp.maxT, S: lastCp.B * lastCp.maxT * H};
                const res = {M, seqLoss, sumSqOut, sumSqGru, plan: this.lastBatch, chunks: n, dims: lastDims, single,
                    fast: {fused, pipeline, prepared: prepHit}};
                if (o.debug) {
                    const lay = this.lay, b = this.b, S = lastDims.S;
                    res.debug = {
                        gg: await this._readBuffer(b.gg, lay.D * 4),
                        gO: await this._readBuffer(b.gO, V * H * 4),
                        gOB: await this._readBuffer(b.gOB, V * 4)
                    };
                    if (n === 1) {
                        res.debug.dhFull = await this._readBuffer(b.dhFull, S * 4);
                        res.debug.ga = await this._readBuffer(b.ga, 3 * S * 4);
                    }
                }
                return res;
            }

            // Which batch sizes are SAFE on this device and which one is the knee of the
            // throughput curve. Pure arithmetic (no GPU needed), so it can run before
            // training and on machines without WebGPU.
            //   o.plan          MyAIGPU.planMemory(...) result for the model/device
            //   o.lengths       input steps (tokens - 1) of every training sequence
            //   o.datasetSize   number of sequences (default: lengths.length)
            //   o.maxBatch      upper limit (default 1024)
            //   o.minUpdatesPerEpoch  keep at least this many optimizer updates per
            //                   epoch (default 8) so large batches do not starve learning
            //   o.saturationRows  rows per chunk at which the GPU counts as busy
            //                   (heuristic, default 8192)
            // "safe"  = a typical batch (90th-percentile length) is ONE chunk, so there is
            //           no chunk-splitting overhead, and the longest sequence fits a chunk.
            // The recommendation is the smallest safe batch whose estimated GPU
            // occupancy is within 10% of the best safe one (smaller batches learn more
            // per example, bigger ones only add padding and memory).
            static recommendBatchSize(o) {
                const plan = o.plan;
                const lengths = (o.lengths && o.lengths.length) ? Array.from(o.lengths).sort((a, c) => a - c) : [32];
                const N = Math.max(1, Math.floor(o.datasetSize || lengths.length));
                const maxBatch = Math.max(2, Math.floor(o.maxBatch || 1024));
                const minUpdates = Math.max(1, Math.floor(o.minUpdatesPerEpoch || 8));
                const sat = Math.max(1, o.saturationRows || 8192);
                const longest = lengths[lengths.length - 1];
                const typical = Math.max(1, lengths[Math.min(lengths.length - 1, Math.floor(0.9 * (lengths.length - 1)))]);
                const perChunk = Math.max(1, Math.min(plan.seqCap, Math.floor(plan.rowCap / typical)));
                const candidates = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024].filter(c => c <= maxBatch && c <= Math.max(2, N));
                const table = candidates.map(B => {
                    const chunks = Math.ceil(B / perChunk);
                    const rowsPerChunk = Math.min(B, perChunk) * typical;
                    const updates = Math.ceil(N / B);
                    return {
                        batchSize: B, chunks, rowsPerChunk,
                        chunkMB: +((rowsPerChunk * plan.bytesPerRow) / MB).toFixed(1),
                        updatesPerEpoch: updates,
                        occupancy: +Math.min(1, rowsPerChunk / sat).toFixed(3),
                        safe: chunks === 1 && longest <= plan.rowCap,
                        enoughUpdates: updates >= minUpdates
                    };
                });
                let pool = table.filter(r => r.safe && r.enoughUpdates);
                let basis = "safe batch sizes with at least " + minUpdates + " updates per epoch";
                if (!pool.length) { pool = table.filter(r => r.safe); basis = "safe batch sizes (the dataset is too small for " + minUpdates + " updates per epoch)"; }
                if (!pool.length) { pool = table.slice(0, 1); basis = "no batch size fits one chunk; using the smallest"; }
                const best = Math.max(...pool.map(r => r.occupancy));
                const pick = pool.find(r => r.occupancy >= 0.9 * best) || pool[0];
                const safeMax = table.filter(r => r.safe).map(r => r.batchSize).pop() || null;
                return {
                    recommended: pick ? pick.batchSize : 2,
                    largestSafe: safeMax,
                    basis,
                    typicalLength: typical, longestSequence: longest, datasetSize: N,
                    rowCap: plan.rowCap, sequencesPerChunkAtTypicalLength: perChunk,
                    table
                };
            }

            // Everything about GPU memory: device limits, the plan, every allocated
            // buffer, pool reuse counters and what the recent batches looked like.
            memoryReport() {
                const lim = this.device.limits || {};
                const buffers = [];
                let total = 0;
                for (const [name, buf] of Object.entries(this.b)) {
                    if (!buf || !buf.size) continue;
                    buffers.push({name, mb: +(buf.size / MB).toFixed(3)});
                    total += buf.size;
                }
                buffers.sort((a, c) => c.mb - a.mb);
                const st = this.stats;
                return {
                    device: {maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize},
                    budgetMB: +(this.budgetBytes / MB).toFixed(1),
                    plan: this.plan ? {...this.plan} : null,
                    rowCapacityAllocated: this.pool.entries.get("cache")
                        ? Math.floor(this.pool.entries.get("cache").capacity / (5 * this.H * 4)) : 0,
                    allocatedMB: +(total / MB).toFixed(2),
                    buffers,
                    pool: this.pool.report(),
                    totals: {...st, avgChunksPerBatch: st.batches ? +(st.chunks / st.batches).toFixed(3) : 0,
                        paddingRatio: st.rows ? +(1 - st.realTokens / st.rows).toFixed(4) : 0,
                        paddingRatioWithoutSplitting: st.baselineRows ? +(1 - st.realTokens / st.baselineRows).toFixed(4) : 0,
                        paddedRowsSaved: Math.max(0, (st.baselineRows || 0) - st.rows),
                        paddingPolicy: this.padTuner ? this.padTuner.summary() : null},
                    lastBatch: this.lastBatch,
                    fast: {...this.fast}, stagingCopies: this.stagingCopies,
                    deviceLost: this.deviceLost ? String(this.deviceLost.message || this.deviceLost.reason) : null
                };
            }

            // Weights + Adam moments back to the CPU (Float32 arrays).
            async readTrainState() {
                const V = this.V, H = this.H, b = this.b;
                return {
                    oW: await this._readBuffer(b.W, V * H * 4), oB: await this._readBuffer(b.B, V * 4),
                    mW: await this._readBuffer(b.mW, V * H * 4), vW: await this._readBuffer(b.vW, V * H * 4),
                    mB: await this._readBuffer(b.mB, V * 4), vB: await this._readBuffer(b.vB, V * 4)
                };
            }

            destroy() {
                if (this.destroyed) return;
                this.destroyed = true;
                for (const k of Object.keys(this.b)) { try { this.b[k].destroy(); } catch (e) { /* ignore */ } }
                this.pool.destroyAll();
                this.staging.destroy();
                this.stagingE.destroy();
                this.device.destroy();
            }
        }

        return {
            MyAIGPU, GpuFailure, GpuBufferPool, PaddingTuner, DEFAULT_PADDING_CANDIDATES, classifyGpuError, WGSL, PAD, BOS,
            cpuOutputLayerReference, cpuGRUForward,
            packMaskedPositions, scatterDhOut, compareArrays, seqPack, packChunk
        };
    })();



    // ---------------------------------------------------------------------
    // GPU helpers used by the GPU blocks
    // ---------------------------------------------------------------------
    async function gpuProbe() {
        const r = await MyAIGPUKit.MyAIGPU.probeRuntime();
        r.extensionRuntime = {
            unsandboxed: !!(Scratch.extensions && Scratch.extensions.unsandboxed),
            inWorker: r.inWorker, inIframe: r.inIframe,
            isSecureContext: r.isSecureContext, crossOriginIsolated: r.crossOriginIsolated
        };
        return r;
    }

    function gpuRng(a) {
        return function () {
            a |= 0; a = a + 0x6D2B79F5 | 0;
            let t = Math.imul(a ^ a >>> 15, 1 | a);
            t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
            return ((t ^ t >>> 14) >>> 0) / 4294967296;
        };
    }

    // Small synthetic GPU-vs-CPU parity check run inside THIS runtime
    // (V=1000, H=48, 16 sequences, PAD/BOS targets, masked prompt prefix).
    async function gpuSelfTest() {
        const T = MyAIGPUKit;
        const V = 1000, H = 48, B = 16, TOL = 1e-4;
        const rand = gpuRng(2024);
        const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
        const oW = Float64Array.from({length: V * H}, () => gauss() * 0.3);
        const oB = Float64Array.from({length: V}, () => gauss() * 0.1);
        const seqs = [];
        for (let i = 0; i < B; i++) {
            const L = 14 + Math.floor(rand() * 35);
            const tokenIDs = Array.from({length: L}, () => 3 + Math.floor(rand() * (V - 3)));
            const Tn = L - 1, prompt = Math.floor(Tn * 0.4);
            const mask = Int8Array.from({length: Tn}, (_, t) => t >= prompt ? 1 : 0);
            if (i === 1 && Tn > prompt + 2) { tokenIDs[prompt + 1] = 0; tokenIDs[prompt + 2] = 2; }
            if (i === 2) mask.fill(0);
            const Hs = new Float64Array(Tn * H);
            for (let k = 0; k < Hs.length; k++) Hs[k] = Math.tanh(gauss() * 1.2);
            seqs.push({Hs, tokenIDs, mask});
        }
        const pack = T.packMaskedPositions(seqs, H);
        const ref = T.cpuOutputLayerReference(oW, oB, V, H, pack.hidden, pack.targets);

        const gpu = await T.MyAIGPU.create({V, H, maxPositions: 4096});
        try {
            gpu.uploadOutputWeights(oW, oB);
            gpu.clearGradients();
            const res = await gpu.outputLayerBatch(pack.hidden, pack.targets, {capture: true});
            const grads = await gpu.readGradients();
            const checks = [
                T.compareArrays("logits", res.logits, ref.logits, TOL),
                T.compareArrays("softmax gradient", res.delta, ref.deltaEffective, TOL),
                T.compareArrays("loss", res.lossPerRow, ref.lossPerRow, TOL),
                T.compareArrays("dH", res.dH, ref.dH, TOL),
                T.compareArrays("gO", grads.gO, ref.gO, TOL),
                T.compareArrays("gOB", grads.gOB, ref.gOB, TOL)
            ];
            let padBosExact = true;
            for (let m = 0; m < pack.M; m++) for (const c of [T.PAD, T.BOS]) {
                if (res.logits[m * V + c] !== 0 || res.delta[m * V + c] !== 0) padBosExact = false;
            }
            for (const c of [T.PAD, T.BOS]) {
                if (grads.gOB[c] !== 0) padBosExact = false;
                for (let h = 0; h < H; h++) if (grads.gO[c * H + h] !== 0) padBosExact = false;
            }
            const dh = T.scatterDhOut(res.dH, pack, seqs);
            let promptZero = true;
            for (let i = 0; i < seqs.length; i++) {
                for (let t = 0; t < seqs[i].mask.length; t++) {
                    if (seqs[i].mask[t] === 1) continue;
                    for (let h = 0; h < H; h++) if (dh[i][t * H + h] !== 0) promptZero = false;
                }
            }
            const ok = checks.every(c => c.pass) && padBosExact && promptZero;
            const tm = res.timings;
            return {
                result: ok ? "PASS" : "FAIL",
                vocabulary: V, hiddenSize: H, positions: pack.M,
                worstNormalisedError: Math.max(...checks.map(c => c.normalised)),
                limit: TOL,
                padBosExactlyZero: padBosExact,
                promptPositionsExactlyZero: promptZero,
                failingChecks: checks.filter(c => !c.pass).map(c => c.name),
                gpuEndToEndMs: +tm.totalMs.toFixed(2),
                submitMs: +tm.submitMs.toFixed(2),
                gpuWaitMs: +tm.gpuWaitMs.toFixed(2),
                readbackMs: +tm.readbackMs.toFixed(2)
            };
        } finally {
            gpu.destroy();
        }
    }

    class MyAI {
        constructor() {
            // Set to true to get the detailed per-token generation logs.
            this.debugLogs = false;

            this._parseCache = new Map();
            // Engine 10 caches / history
            this._datasetCache = new Map();
            this._datasetCacheStats = {hits: 0, misses: 0, entries: 0, tokens: 0};
            this._vocabFingerprints = new WeakMap();
            this._lastDatasetPrep = null;
            this._perfHistory = null;
            this._flatCache = new WeakMap();
            this._validModels = new WeakSet();
            this._validVocabs = new WeakSet();
            this._validEmbeddings = new WeakSet();
            this._vocabMaps = new WeakMap();
            this._vocabMatches = new WeakMap();
            this._channel = null;
            this._blockBufs = new WeakMap();

            // Set to true to print where training time goes (forward, output
            // layer, GRU backward, weight gradients, optimizer).
            this.profileTraining = true;

            // WebAssembly SIMD kernels for the output layer (auto-fallback).
            this.useWasm = true;
            this._wasmModule = null;
            this._wasmTried = false;

            // Training schedule used when trainLanguageModel gets no override.
            //   lrSchedule: "cosine" | "linear" | "constant"
            //     (constant = the old behaviour: a fixed learning rate)
            //   warmupFraction: share of the update steps spent ramping up
            //   minLearningRateFraction: where the decay ends (x base rate)
            //   keepBestCheckpoint: with a validation set, return the weights
            //     from the best validation epoch instead of the last epoch
            this.trainingDefaults = {
                lrSchedule: "cosine",
                warmupFraction: 0.05,
                minLearningRateFraction: 0.1,

                // Validation-driven early stopping. These defaults apply to
                // validated training; without a validation set, training runs
                // for the requested epoch count because there is no safe signal
                // for deciding when generalization has stopped improving.
                earlyStopping: true,
                earlyStoppingPatience: 5,
                earlyStoppingMinDelta: 0.001,
                earlyStoppingMinEpochs: 10,
                keepBestCheckpoint: true,

                // Sequences per optimizer update. This default can be changed
                // at runtime from a TurboWarp script with the
                // "set training batch size to [SIZE]" block. The current
                // development default is 64; valid runtime values are 1-1024.
                batchSize: 64,

                // Sampled softmax for TRAINING only. 0 = exact softmax over the
                // whole vocabulary (original). N > 0 = score only the correct
                // tokens plus ~N sampled wrong tokens per sequence. Much faster
                // for big vocabularies; changes the training objective, so
                // compare validation loss against the exact setting. Try 256.
                // Evaluation and generation always use the exact softmax.
                sampledSoftmaxNegatives: 0,

                // WebGPU (both fall back to the CPU automatically when WebGPU
                // is missing or a built-in self-check fails).
                //   gpuEvaluation: the CPU still runs the GRU, but the output
                //     layer scores of every evaluation pass run on the GPU.
                //   gpuTraining: output layer + Adam for the output weights run
                //     on the GPU. Needs batchSize >= 2 (try 32), exact softmax
                //     and Adam. The GPU works in Float32, so results differ
                //     slightly from the CPU path.
                //   gpuMinVocabulary: the GPU is only used for vocabularies at
                //     least this large (small models are faster on the CPU).
                //   gpuForward: with either of the above, the GRU forward pass also
                //     runs on the GPU (fused with the output layer in training).
                //   gpuBackward: with gpuTraining, the GRU backward pass, the GRU
                //     weight gradients and the GRU Adam update also run on the
                //     GPU (nothing but loss, two norms and the embedding
                //     gradients crosses back). Checked once at start-up against
                //     the CPU backward pass; falls back automatically.
                gpuEvaluation: true,
                gpuTraining: true,
                gpuForward: true,
                gpuBackward: true,
                //   Chunked GPU backward (Engine 9): a batch that does not fit the
                //   GPU buffers is split into chunks; gradients accumulate across
                //   chunks and ONE optimizer step is applied per batch.
                //     gpuChunking: false = Engine 8 behaviour (a batch that needs
                //       several chunks is reported as batch-too-large)
                //     gpuMemoryBudgetMB: GPU memory for the per-chunk buffers
                //     gpuChunkRows / gpuChunkSequences: 0 = automatic, else an
                //       upper limit per chunk (useful for testing)
                //     gpuSortChunksByLength: longest sequences first, so chunks
                //       carry little padding
                gpuChunking: true,
                gpuMemoryBudgetMB: 256,
                gpuChunkRows: 0,
                gpuChunkSequences: 0,
                gpuSortChunksByLength: true,
                //   Padding-aware sub-batching (Engine 10.1). Splits a length-sorted
                //   batch into chunks of similar length (same gradients, fewer padded
                //   rows). gpuPaddingPolicy: "auto" (measure and keep the faster
                //   policy), "off" (Engine 9/10 chunking), "aggressive", or a number
                //   (= price of one extra chunk, in padded rows).
                gpuPaddingPolicy: "auto",
                gpuMaxChunksPerBatch: 8,
                //   batchLayout "length-pooled" (see createBatchLayout): batches of
                //   similar length drawn from random pools of batchPoolFactor batches.
                batchPoolFactor: 16,
                gpuMinVocabulary: 1000,
                // Engine 10 performance switches. Set the first four to false (and keep
                // batchLayout "random", autoBatchSize false) to run exactly like Engine 9.
                gpuFusedKernels: true,    // fused output-layer kernels (verified at start-up)
                gpuPipeline: true,        // submit chunk k+1 before reading back chunk k
                precomputeBatches: true,  // packed upload arrays, prefetch of the next batch
                datasetCache: true,       // tokenize an unchanged dataset only once
                batchLayout: "random",    // or "length-bucketed" / "length-pooled" (see createBatchLayout)
                autoBatchSize: false      // true: use the recommended batch size (GPU runs)
            };

            // Test hook: a function(opts) -> Promise<engine> replacing MyAIGPU.create.
            this.gpuFactory = null;
            // Exposed for the GPU test page (kernel-level parity checks).
            this.gpuKit = MyAIGPUKit;

            // Private development-only Discord logging configuration.
            // Configure it at project start with the Discord setup block.
            // Do NOT publish a project containing the logging token.
            this._discordConfig = null;
            this._discordQueue = [];
            this._discordQueueRunning = false;
        }

        getInfo() {
            return {
                id: "myai",
                name: "My AI",
                color1: "#3978C5",
                color2: "#285B9B",
                color3: "#194477",
                blocks: [
                    // Original neural-network blocks.
                    {
                        opcode: "calculateNeuron",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate neuron x1 [X1] x2 [X2] w1 [W1] w2 [W2] bias [BIAS]",
                        arguments: {
                            X1: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            X2: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            W1: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            W2: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            BIAS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}
                        }
                    },
                    {
                        opcode: "relu",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "ReLU [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "sigmoid",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sigmoid [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "tanh",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tanh [X]",
                        arguments: {X: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}}
                    },
                    {
                        opcode: "calculateLayer",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate layer inputs [INPUTS] weights [WEIGHTS] biases [BIASES] activation [ACTIVATION]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]"},
                            WEIGHTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[[1,1]]"},
                            BIASES: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"},
                            ACTIVATION: {type: Scratch.ArgumentType.STRING, defaultValue: "relu"}
                        }
                    },
                    {
                        opcode: "calculateNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate network inputs [INPUTS] layers [LAYERS]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1,2]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"}
                        }
                    },
                    {
                        opcode: "calculateMSE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMAE",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMSEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MSE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateMAEDerivative",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate MAE derivative target [TARGET] prediction [PREDICTION]",
                        arguments: {
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            PREDICTION: {type: Scratch.ArgumentType.STRING, defaultValue: "[0]"}
                        }
                    },
                    {
                        opcode: "calculateBackpropagation",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "calculate backpropagation inputs [INPUTS] layers [LAYERS] target [TARGET]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"}
                        }
                    },
                    {
                        opcode: "trainNetwork",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train network inputs [INPUTS] layers [LAYERS] target [TARGET] learning rate [RATE]",
                        arguments: {
                            INPUTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            TARGET: {type: Scratch.ArgumentType.STRING, defaultValue: "[1]"},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01}
                        }
                    },
                    {
                        opcode: "trainDataset",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train dataset layers [LAYERS] examples [EXAMPLES] epochs [EPOCHS] learning rate [RATE]",
                        arguments: {
                            LAYERS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"},
                            EXAMPLES: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '[{"inputs":[1],"target":[2]}]'
                            },
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 10},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01}
                        }
                    },

                    // Text and vocabulary blocks from 0.6A.
                    {
                        opcode: "tokenizeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "tokenize text [TEXT]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"}
                        }
                    },
                    {
                        opcode: "createVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create vocabulary from text [TEXT]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"}
                        }
                    },
                    {
                        opcode: "addToVocabulary",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "add text [TEXT] to vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "I am learning."},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    },
                    {
                        opcode: "encodeText",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "encode text [TEXT] with vocabulary [VOCAB]",
                        arguments: {
                            TEXT: {type: Scratch.ArgumentType.STRING, defaultValue: "Hello, how are you?"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "decodeTokens",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "decode tokens [TOKENS] with vocabulary [VOCAB]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4,5,6,7,8,9,3]"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello",",","how","are","you","?"]}'
                            }
                        }
                    },
                    {
                        opcode: "vocabularySize",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "vocabulary size [VOCAB]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            }
                        }
                    },

                    // Embedding blocks from 0.6B.
                    {
                        opcode: "createEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create embeddings vocabulary [VOCAB] dimensions [DIMENSIONS] seed [SEED]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"]}'
                            },
                            DIMENSIONS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 8},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "extendEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "extend embedding table [EMBEDDINGS] to vocabulary [VOCAB] seed [SEED]",
                        arguments: {
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            },
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world","new"]}'
                            },
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "lookupEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "look up embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]"},
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            }
                        }
                    },
                    {
                        opcode: "averageEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "average embeddings token IDs [TOKENS] table [EMBEDDINGS]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4,5]"},
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            }
                        }
                    },
                    {
                        opcode: "updateEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "update embedding table [EMBEDDINGS] token IDs [TOKENS] gradients [GRADIENTS] learning rate [RATE]",
                        arguments: {
                            EMBEDDINGS: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"vocabularySize":6,"dimensions":2,"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"],"values":[[0,0],[0,0],[0,0],[0,0],[0.1,0.2],[0.3,0.4]]}'
                            },
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[4]"},
                            GRADIENTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[[0.5,-0.5]]"},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.1}
                        }
                    },

                    // Recurrent language-model blocks, upgraded to GRU in 0.7.
                    {
                        opcode: "createSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "create sequence model vocabulary [VOCAB] embeddings [EMBEDDINGS] hidden size [HIDDEN] seed [SEED]",
                        arguments: {
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>","hello","world"]}'
                            },
                            EMBEDDINGS: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            HIDDEN: {type: Scratch.ArgumentType.NUMBER, defaultValue: 16},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "updateSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "update sequence model [MODEL] vocabulary [VOCAB] embeddings [EMBEDDINGS] seed [SEED]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            EMBEDDINGS: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "growSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "grow sequence model [MODEL] to hidden size [HIDDEN] seed [SEED]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            HIDDEN: {type: Scratch.ArgumentType.NUMBER, defaultValue: 48},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "setTrainingBatchSize",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "set training batch size to [SIZE]",
                        arguments: {
                            SIZE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 64}
                        }
                    },
                    {
                        opcode: "trainingBatchSize",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "training batch size"
                    },
                    {
                        opcode: "setEarlyStopping",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "set early stopping [ENABLED] patience [PATIENCE] min improvement [DELTA] minimum epochs [MINEPOCHS]",
                        arguments: {
                            ENABLED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            PATIENCE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 5},
                            DELTA: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.001},
                            MINEPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 10}
                        }
                    },
                    {
                        opcode: "trainSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train sequence model [MODEL] vocabulary [VOCAB] dataset [DATASET] epochs [EPOCHS] learning rate [RATE] BPTT length [WINDOW]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'},
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"hello gef"},{"text":"my name is gef"}]'},
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.003},
                            WINDOW: {type: Scratch.ArgumentType.NUMBER, defaultValue: 32}
                        }
                    },
                    {
                        opcode: "trainSequenceModelValidated",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "train sequence model [MODEL] vocabulary [VOCAB] dataset [DATASET] validation set [VALIDATION] epochs [EPOCHS] learning rate [RATE] BPTT length [WINDOW] shuffle seed [SEED] (0 = random)",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'},
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"user: hello. gef: hello!"}]'},
                            VALIDATION: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"user: hi. gef: hi!"}]'},
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 10},
                            RATE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.003},
                            WINDOW: {type: Scratch.ArgumentType.NUMBER, defaultValue: 32},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}
                        }
                    },
                    {
                        opcode: "extractTrainedModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "extract trained model from result [RESULT]",
                        arguments: {
                            RESULT: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: "{}"
                                }
                        }
                    },
                    {
                        opcode: "setSequenceModelName",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "set model [MODEL] name to [NAME]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            NAME: {type: Scratch.ArgumentType.STRING, defaultValue: "GEF"}
                        }
                    },
                    {
                        opcode: "sequenceModelName",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "model name [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "runSequence",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "run sequence token IDs [TOKENS] model [MODEL]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4]"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "predictNextToken",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "predict next token after IDs [TOKENS] model [MODEL]",
                        arguments: {
                            TOKENS: {type: Scratch.ArgumentType.STRING, defaultValue: "[2,4]"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    // Text generation block, now backed by the GRU model.
                    {
                        opcode: "generateResponse",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generate response to [PROMPT] model [MODEL] vocabulary [VOCAB] max tokens [MAX]",
                        arguments: {
                            PROMPT: {type: Scratch.ArgumentType.STRING, defaultValue: "user: what is an and gate? gef:"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            MAX: {type: Scratch.ArgumentType.NUMBER, defaultValue: 50}
                        }
                    },
                    {
                        opcode: "generateResponseSampled",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generate response to [PROMPT] model [MODEL] vocabulary [VOCAB] max tokens [MAX] temperature [TEMPERATURE] top-k [TOPK] (0 = off) top-p [TOPP] (1 = off) seed [SEED] (0 = random)",
                        arguments: {
                            PROMPT: {type: Scratch.ArgumentType.STRING, defaultValue: "user: hello. gef:"},
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            MAX: {type: Scratch.ArgumentType.NUMBER, defaultValue: 50},
                            TEMPERATURE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.8},
                            TOPK: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0},
                            TOPP: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}
                        }
                    },
                    {
                        opcode: "getModelEmbeddings",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "get embeddings from model [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "sequenceModelInfo",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "sequence model information [MODEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },

                    // Generalization tools: measure learning on unseen text.
                    {
                        opcode: "splitDataset",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "split dataset [DATASET] validation fraction [FRACTION] seed [SEED]",
                        arguments: {
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"hello gef"},{"text":"my name is gef"}]'},
                            FRACTION: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0.2},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 12345}
                        }
                    },
                    {
                        opcode: "evaluateSequenceModel",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "evaluate sequence model [MODEL] vocabulary [VOCAB] dataset [DATASET]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'},
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"hello gef"}]'}
                        }
                    },
                    {
                        opcode: "gradientCheck",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "gradient check seed [SEED] samples per parameter group [SAMPLES]",
                        arguments: {
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            SAMPLES: {type: Scratch.ArgumentType.NUMBER, defaultValue: 5}
                        }
                    },
                    {
                        opcode: "generalizationReport",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generalization report model [MODEL] vocabulary [VOCAB] training set [TRAIN] validation set [VALIDATION]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'},
                            TRAIN: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"hello gef"}]'},
                            VALIDATION: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"text":"my name is gef"}]'}
                        }
                    },

                    // Engine 11: generation quality evaluation (read-only).
                    {
                        blockType: Scratch.BlockType.LABEL,
                        text: "Generation quality evaluation (Engine 11)"
                    },
                    {
                        opcode: "generationDefaultSuiteBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "default generation test suite"
                    },
                    {
                        opcode: "generationSuiteFromDatasetBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generation test suite from dataset [DATASET] count [COUNT] seed [SEED] category [CATEGORY] assistant name [SPEAKER]",
                        arguments: {
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: '[{"prompt":"hello","response":"hi there"}]'},
                            COUNT: {type: Scratch.ArgumentType.NUMBER, defaultValue: 20},
                            SEED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1},
                            CATEGORY: {type: Scratch.ArgumentType.STRING, defaultValue: "validation"},
                            SPEAKER: {type: Scratch.ArgumentType.STRING, defaultValue: "gef"}
                        }
                    },
                    {
                        opcode: "runGenerationTestsBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "run generation tests: model [MODEL] vocabulary [VOCAB] suite [SUITE] settings [SETTINGS] label [LABEL]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            VOCAB: {
                                type: Scratch.ArgumentType.STRING,
                                defaultValue: '{"tokens":["<PAD>","<UNK>","<BOS>","<EOS>"]}'
                            },
                            SUITE: {type: Scratch.ArgumentType.STRING, defaultValue: "default"},
                            SETTINGS: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            LABEL: {type: Scratch.ArgumentType.STRING, defaultValue: "checkpoint 1"}
                        }
                    },
                    {
                        opcode: "compareGenerationPairBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "compare generation reports: baseline [BASELINE] candidate [CANDIDATE]",
                        arguments: {
                            BASELINE: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"},
                            CANDIDATE: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "compareGenerationListBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "compare generation report list [REPORTS] (first is the baseline)",
                        arguments: {
                            REPORTS: {type: Scratch.ArgumentType.STRING, defaultValue: "[]"}
                        }
                    },
                    {
                        opcode: "generationReportSummaryBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generation report summary [REPORT]",
                        arguments: {
                            REPORT: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },
                    {
                        opcode: "generationReportResultBlock",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "generation report result for prompt id [ID] from [REPORT]",
                        arguments: {
                            ID: {type: Scratch.ArgumentType.STRING, defaultValue: "definitions-01"},
                            REPORT: {type: Scratch.ArgumentType.STRING, defaultValue: "{}"}
                        }
                    },

                    // Private development Discord logging blocks.
                    {
                        blockType: Scratch.BlockType.LABEL,
                        text: "Discord logging (private development)"
                    },
                    {
                        opcode: "configureDiscord",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "configure Discord Worker [URL] token [TOKEN]",
                        arguments: {
                            URL: {type: Scratch.ArgumentType.STRING, defaultValue: "https://gef-discord.example.workers.dev"},
                            TOKEN: {type: Scratch.ArgumentType.STRING, defaultValue: ""}
                        }
                    },
                    {
                        opcode: "logDiscord",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "LogDiscord [MESSAGE]",
                        arguments: {
                            MESSAGE: {type: Scratch.ArgumentType.STRING, defaultValue: "GEF is online."}
                        }
                    },
                    {
                        opcode: "logDiscordDiagnostic",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "LogDiscord diagnostic title [TITLE] details [MESSAGE]",
                        arguments: {
                            TITLE: {type: Scratch.ArgumentType.STRING, defaultValue: "GEF diagnostic"},
                            MESSAGE: {type: Scratch.ArgumentType.STRING, defaultValue: "Diagnostic completed."}
                        }
                    },
                    {
                        opcode: "logDiscordRelease",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "LogDiscord release version [VERSION] title [TITLE] notes [MESSAGE]",
                        arguments: {
                            VERSION: {type: Scratch.ArgumentType.STRING, defaultValue: "0.1.0"},
                            TITLE: {type: Scratch.ArgumentType.STRING, defaultValue: "GEF release"},
                            MESSAGE: {type: Scratch.ArgumentType.STRING, defaultValue: "Release notes go here."}
                        }
                    },

                    // GPU (experimental): WebGPU output layer, stage 1.
                    {
                        blockType: Scratch.BlockType.LABEL,
                        text: "GPU (experimental)"
                    },
                    {
                        opcode: "gpuStatus",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "GPU status"
                    },
                    {
                        opcode: "gpuDetails",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "GPU details"
                    },
                    {
                        opcode: "gpuSelfTest",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "GPU output-layer self-test"
                    },
                    {
                        opcode: "gpuMemoryPlan",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "GPU memory plan: vocabulary [VOCAB] hidden [HIDDEN] embedding [EMBED] batch size [BATCH] longest sequence [LENGTH] memory budget MB [BUDGET]",
                        arguments: {
                            VOCAB: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1234},
                            HIDDEN: {type: Scratch.ArgumentType.NUMBER, defaultValue: 64},
                            EMBED: {type: Scratch.ArgumentType.NUMBER, defaultValue: 32},
                            BATCH: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1024},
                            LENGTH: {type: Scratch.ArgumentType.NUMBER, defaultValue: 60},
                            BUDGET: {type: Scratch.ArgumentType.NUMBER, defaultValue: 256}
                        }
                    },
                    {
                        opcode: "gpuBatchAdvice",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "recommend training batch size: model [MODEL] vocabulary [VOCAB] dataset [DATASET] time it on this GPU (1 = yes, 0 = estimate only) [MEASURE]",
                        arguments: {
                            MODEL: {type: Scratch.ArgumentType.STRING, defaultValue: ""},
                            VOCAB: {type: Scratch.ArgumentType.STRING, defaultValue: ""},
                            DATASET: {type: Scratch.ArgumentType.STRING, defaultValue: ""},
                            MEASURE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 0}
                        }
                    },
                    {
                        opcode: "performanceBenchmark",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "performance benchmark: examples [EXAMPLES] epochs [EPOCHS] batch size [BATCH] vocabulary [VOCABSIZE] allowed slowdown % [TOLERANCE] earlier result to compare with (blank = last stored) [BASELINE]",
                        arguments: {
                            EXAMPLES: {type: Scratch.ArgumentType.NUMBER, defaultValue: 64},
                            EPOCHS: {type: Scratch.ArgumentType.NUMBER, defaultValue: 2},
                            BATCH: {type: Scratch.ArgumentType.NUMBER, defaultValue: 32},
                            VOCABSIZE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 1500},
                            TOLERANCE: {type: Scratch.ArgumentType.NUMBER, defaultValue: 10},
                            BASELINE: {type: Scratch.ArgumentType.STRING, defaultValue: ""}
                        }
                    },
                    {
                        opcode: "enginePerformanceInfo",
                        blockType: Scratch.BlockType.REPORTER,
                        text: "engine performance settings and cache status"
                    },
                    {
                        opcode: "clearEngineCaches",
                        blockType: Scratch.BlockType.COMMAND,
                        text: "clear engine caches (prepared datasets and parsed JSON)"
                    }
                ]
            };
        }

        // ==================================================
        // COMMON HELPERS
        // ==================================================

        // Large JSON strings (models, vocabularies, embedding tables) are parsed
        // once and reused while the block keeps receiving the same text.
        // Callers must treat the returned value as read-only (all of them do).
        parseJSON(value, name) {
            const cacheable = typeof value === "string" && value.length > 256 &&
                (name === "Sequence model" || name === "Vocabulary" ||
                    name === "Embedding table" || name === "Training dataset" || name === "Validation dataset");

            if (cacheable) {
                const cached = this._parseCache.get(name);
                if (cached && cached.text === value) return cached.value;
            }

            let parsed;
            try {
                parsed = JSON.parse(value);
            } catch (error) {
                throw new Error(name + " must contain valid JSON.");
            }

            if (cacheable) this._parseCache.set(name, {text: value, value: parsed});
            return parsed;
        }

        numberArray(value, name) {
            if (!Array.isArray(value) || value.length === 0) {
                throw new Error(name + " must be a non-empty number array.");
            }

            for (let i = 0; i < value.length; i++) {
                const number = value[i];
                if (typeof number !== "number" || !Number.isFinite(number)) {
                    throw new Error(name + " must contain only finite numbers.");
                }
            }

            return value;
        }

        copyLayers(layers) {
            return JSON.parse(JSON.stringify(layers));
        }

        report(callback) {
            try {
                return JSON.stringify(callback());
            } catch (error) {
                return JSON.stringify({
                    error: error.message || "An unknown error occurred."
                });
            }
        }

        // Async version of report() for long jobs. It lets TurboWarp/the browser
        // process clicks and redraws while training continues.
        async reportAsync(callback) {
            try {
                return JSON.stringify(await callback());
            } catch (error) {
                return JSON.stringify({
                    error: error && error.message ? error.message : "An unknown error occurred."
                });
            }
        }

        // Configure the Cloudflare Worker used by this private development copy.
        // The URL is not secret; the bearer token is. Never put the token in a
        // public project or a public extension source file.
        configureDiscord(args) {
            try {
                const rawUrl = String(args.URL || "").trim().replace(/\/+$/, "");
                const token = String(args.TOKEN || "").trim();
                const parsed = new URL(rawUrl);
                if (parsed.protocol !== "https:") {
                    throw new Error("The Discord Worker URL must use HTTPS.");
                }
                if (parsed.pathname !== "" && parsed.pathname !== "/") {
                    throw new Error("Enter the Worker base URL only; do not add /log or /health.");
                }
                if (!token) throw new Error("The GEF logging token cannot be empty.");
                this._discordConfig = {url: parsed.origin, token};
                console.info("GEF Discord logging configured for", parsed.origin);
            } catch (error) {
                this._discordConfig = null;
                console.error("GEF Discord configuration failed:", error.message || error);
            }
        }

        // Send one authenticated event to the Cloudflare Worker.
        async _sendDiscordLog(type, payload) {
            if (!this._discordConfig) {
                throw new Error("Discord logging is not configured. Run the configure Discord block first.");
            }
            const url = this._discordConfig.url + "/log";
            const request = typeof Scratch.fetch === "function"
                ? Scratch.fetch.bind(Scratch)
                : (typeof fetch === "function" ? fetch.bind(globalThis) : null);
            if (!request) throw new Error("This runtime does not provide a network request API.");

            const response = await request(url, {
                method: "POST",
                headers: {
                    "Authorization": "Bearer " + this._discordConfig.token,
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({type, ...payload})
            });

            let result = null;
            try { result = await response.json(); } catch (e) { /* response may not be JSON */ }
            if (!response.ok || (result && result.ok === false)) {
                const error = new Error(
                    result && result.error ? result.error : "Discord logging request failed with HTTP " + response.status
                );
                error.status = response.status;
                throw error;
            }
            return result || {ok: true};
        }

        // Queue automatic events so network delays or errors cannot pause
        // model training. Events are sent in order.
        queueDiscordLog(type, payload) {
            if (!this._discordConfig) return false;
            if (this._discordQueue.length >= 250) {
                this._discordQueue.shift();
                console.warn("GEF Discord log queue reached 250 events; dropped its oldest pending event.");
            }
            this._discordQueue.push({type, payload});
            if (!this._discordQueueRunning) void this._drainDiscordQueue();
            return true;
        }

        async _drainDiscordQueue() {
            if (this._discordQueueRunning) return;
            this._discordQueueRunning = true;
            try {
                while (this._discordQueue.length) {
                    const item = this._discordQueue.shift();
                    let sent = false;
                    for (let attempt = 0; attempt < 3 && !sent; attempt++) {
                        try {
                            await this._sendDiscordLog(item.type, item.payload);
                            sent = true;
                        } catch (error) {
                            const status = Number(error && error.status);
                            const retryable = !status || status === 429 || status >= 500;
                            if (!retryable || attempt === 2) {
                                console.warn("GEF Discord log was not delivered:", error.message || error);
                                break;
                            }
                            await new Promise(resolve => setTimeout(resolve, 500 * (attempt + 1)));
                        }
                    }
                }
            } finally {
                this._discordQueueRunning = false;
                if (this._discordQueue.length) void this._drainDiscordQueue();
            }
        }

        // Manual log event. This command waits for the server response and
        // reports success/failure in the browser console.
        async logDiscord(args) {
            try {
                await this._sendDiscordLog("manual", {
                    title: "GEF Manual Log",
                    message: String(args.MESSAGE || "").trim()
                });
                console.info("GEF Discord manual log sent.");
            } catch (error) {
                console.warn("GEF Discord manual log failed:", error.message || error);
            }
        }

        async logDiscordDiagnostic(args) {
            try {
                await this._sendDiscordLog("diagnostic", {
                    title: String(args.TITLE || "GEF Diagnostic"),
                    message: String(args.MESSAGE || "").trim()
                });
                console.info("GEF Discord diagnostic log sent.");
            } catch (error) {
                console.warn("GEF Discord diagnostic log failed:", error.message || error);
            }
        }

        async logDiscordRelease(args) {
            try {
                await this._sendDiscordLog("release", {
                    version: String(args.VERSION || "").trim(),
                    title: String(args.TITLE || "GEF Release"),
                    message: String(args.MESSAGE || "").trim()
                });
                console.info("GEF Discord release log sent.");
            } catch (error) {
                console.warn("GEF Discord release log failed:", error.message || error);
            }
        }

        // Pause briefly so the browser can update the page between training steps.
        // MessageChannel avoids the 4 ms minimum delay that nested setTimeout has.
        yieldToBrowser() {
            if (typeof MessageChannel !== "undefined") {
                if (!this._channel) {
                    const channel = new MessageChannel();
                    this._channel = {channel, resolvers: []};
                    channel.port1.onmessage = () => {
                        const resolve = this._channel.resolvers.shift();
                        if (resolve) resolve();
                    };
                }
                return new Promise(resolve => {
                    this._channel.resolvers.push(resolve);
                    this._channel.channel.port2.postMessage(0);
                });
            }
            return new Promise(resolve => setTimeout(resolve, 0));
        }

        // Yields only when ~20 ms of work has built up since the last yield.
        async maybeYield(clock) {
            if (now() - clock.last >= 20) {
                const waitStart = now();
                await this.yieldToBrowser();
                clock.last = now();
                clock.yielded += clock.last - waitStart;
            }
        }

        // Repeatable random numbers make experiments reproducible.
        seededRandom(seed) {
            let state = Math.trunc(seed) >>> 0;

            return function () {
                state = (state + 0x6D2B79F5) >>> 0;
                let value = state;
                value = Math.imul(value ^ (value >>> 15), value | 1);
                value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
                return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
            };
        }

        // Fisher-Yates shuffle (in place). Pass this.seededRandom(seed) as
        // `random` for reproducible benchmarks; defaults to Math.random.
        shuffleArray(array, random) {
            const rand = random || Math.random;

            for (let i = array.length - 1; i > 0; i--) {
                const j = Math.floor(rand() * (i + 1));
                const tmp = array[i];
                array[i] = array[j];
                array[j] = tmp;
            }

            return array;
        }

        // ==================================================
        // ACTIVATION FUNCTIONS AND DENSE NETWORK
        // ==================================================

        activate(value, activation) {
            switch (activation || "none") {
                case "relu":
                    return Math.max(0, value);

                case "sigmoid":
                    if (value >= 0) return 1 / (1 + Math.exp(-value));
                    const exp = Math.exp(value);
                    return exp / (1 + exp);

                case "tanh":
                    return Math.tanh(value);

                case "none":
                case "linear":
                    return value;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        // Returns a plain function so hot loops do not re-run a string switch.
        activationFunction(activation) {
            switch (activation || "none") {
                case "relu": return v => (v > 0 ? v : 0);
                case "sigmoid": return sig;
                case "tanh": return Math.tanh;
                case "none":
                case "linear": return v => v;
                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        activationDerivative(z, output, activation) {
            switch (activation || "none") {
                case "relu":
                    return z > 0 ? 1 : 0;

                case "sigmoid":
                    return output * (1 - output);

                case "tanh":
                    return 1 - output * output;

                case "none":
                case "linear":
                    return 1;

                default:
                    throw new Error("Unknown activation: " + activation);
            }
        }

        validateLayers(layers, inputCount) {
            if (!Array.isArray(layers) || layers.length === 0) {
                throw new Error("Layers must be a non-empty array.");
            }

            let expectedInputs = inputCount;

            for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
                const layer = layers[layerIndex];

                if (!layer || typeof layer !== "object") {
                    throw new Error("Layer " + layerIndex + " is invalid.");
                }

                if (!Array.isArray(layer.weights) || layer.weights.length === 0) {
                    throw new Error("Layer " + layerIndex + " needs weights.");
                }

                if (!Array.isArray(layer.biases) ||
                    layer.biases.length !== layer.weights.length) {
                    throw new Error("Layer " + layerIndex +
                        " has an incorrect number of biases.");
                }

                const activation = layer.activation || "none";

                if (!["none", "linear", "relu", "sigmoid", "tanh"].includes(activation)) {
                    throw new Error("Unsupported activation: " + activation);
                }

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const weights = layer.weights[neuron];

                    if (!Array.isArray(weights) || weights.length !== expectedInputs) {
                        throw new Error("Layer " + layerIndex +
                            " neuron " + neuron + " has the wrong number of weights.");
                    }

                    for (let w = 0; w < weights.length; w++) {
                        const weight = weights[w];
                        if (typeof weight !== "number" || !Number.isFinite(weight)) {
                            throw new Error("Weights must be finite numbers.");
                        }
                    }

                    if (typeof layer.biases[neuron] !== "number" ||
                        !Number.isFinite(layer.biases[neuron])) {
                        throw new Error("Biases must be finite numbers.");
                    }
                }

                expectedInputs = layer.weights.length;
            }

            return true;
        }

        layerForward(inputs, weights, biases, activation) {
            this.numberArray(inputs, "Inputs");

            if (!Array.isArray(weights) || weights.length === 0) {
                throw new Error("Weights must be a non-empty array.");
            }

            if (!Array.isArray(biases) || biases.length !== weights.length) {
                throw new Error("Bias count must match neuron count.");
            }

            const act = this.activationFunction(activation);
            const n = inputs.length;
            const outputs = new Array(weights.length);

            for (let neuron = 0; neuron < weights.length; neuron++) {
                const row = weights[neuron];

                if (!Array.isArray(row) || row.length !== n) {
                    throw new Error("The number of weights must match the inputs.");
                }

                let z = biases[neuron];
                for (let i = 0; i < n; i++) z += inputs[i] * row[i];

                outputs[neuron] = act(z);
            }

            return outputs;
        }

        // Forward pass with no validation (callers validate first).
        forwardUnchecked(inputs, layers) {
            let current = inputs;

            for (let l = 0; l < layers.length; l++) {
                const layer = layers[l];
                const act = this.activationFunction(layer.activation);
                const count = layer.weights.length;
                const next = new Array(count);
                const n = current.length;

                for (let neuron = 0; neuron < count; neuron++) {
                    const row = layer.weights[neuron];
                    let z = layer.biases[neuron];
                    for (let i = 0; i < n; i++) z += current[i] * row[i];
                    next[neuron] = act(z);
                }

                current = next;
            }

            return current === inputs ? inputs.slice() : current;
        }

        forward(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);
            return this.forwardUnchecked(inputs, layers);
        }

        forwardWithCacheUnchecked(inputs, layers) {
            const activations = [inputs.slice()];
            const zValues = [];
            let current = activations[0];

            for (let l = 0; l < layers.length; l++) {
                const layer = layers[l];
                const act = this.activationFunction(layer.activation);
                const count = layer.weights.length;
                const layerZ = new Array(count);
                const layerOutputs = new Array(count);
                const n = current.length;

                for (let neuron = 0; neuron < count; neuron++) {
                    const row = layer.weights[neuron];
                    let z = layer.biases[neuron];
                    for (let i = 0; i < n; i++) z += current[i] * row[i];
                    layerZ[neuron] = z;
                    layerOutputs[neuron] = act(z);
                }

                zValues.push(layerZ);
                activations.push(layerOutputs);
                current = layerOutputs;
            }

            return {predictions: current, activations, zValues};
        }

        forwardWithCache(inputs, layers) {
            this.numberArray(inputs, "Inputs");
            this.validateLayers(layers, inputs.length);
            return this.forwardWithCacheUnchecked(inputs, layers);
        }

        // ==================================================
        // LOSS FUNCTIONS
        // ==================================================

        mse(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return this.mseUnchecked(target, prediction);
        }

        mseUnchecked(target, prediction) {
            let total = 0;

            for (let i = 0; i < target.length; i++) {
                const difference = prediction[i] - target[i];
                total += difference * difference;
            }

            return total / target.length;
        }

        mae(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            let total = 0;

            for (let i = 0; i < target.length; i++) {
                total += Math.abs(prediction[i] - target[i]);
            }

            return total / target.length;
        }

        mseDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) =>
                2 * (value - target[i]) / target.length
            );
        }

        maeDerivative(target, prediction) {
            this.numberArray(target, "Target");
            this.numberArray(prediction, "Prediction");

            if (target.length !== prediction.length) {
                throw new Error("Target and prediction sizes must match.");
            }

            return prediction.map((value, i) => {
                const difference = value - target[i];

                if (difference > 0) return 1 / target.length;
                if (difference < 0) return -1 / target.length;
                return 0;
            });
        }

        // ==================================================
        // BACKPROPAGATION
        // ==================================================

        // Backward pass that only produces the per-neuron deltas.
        computeDeltas(layers, cache, target) {
            const predictions = cache.predictions;

            if (target.length !== predictions.length) {
                throw new Error("Target size must match network output size.");
            }

            const layerCount = layers.length;
            const deltas = new Array(layerCount);
            const last = layerCount - 1;

            deltas[last] = new Array(predictions.length);

            const outputActivation = layers[last].activation || "none";

            for (let neuron = 0; neuron < predictions.length; neuron++) {
                const lossDerivative =
                    2 * (predictions[neuron] - target[neuron]) / predictions.length;

                deltas[last][neuron] = lossDerivative * this.activationDerivative(
                    cache.zValues[last][neuron],
                    predictions[neuron],
                    outputActivation
                );
            }

            for (let layerIndex = last - 1; layerIndex >= 0; layerIndex--) {
                const layer = layers[layerIndex];
                const nextLayer = layers[layerIndex + 1];
                const activation = layer.activation || "none";
                const count = layer.weights.length;
                const nextCount = nextLayer.weights.length;
                const nextDeltas = deltas[layerIndex + 1];
                const current = new Array(count);

                for (let neuron = 0; neuron < count; neuron++) {
                    let error = 0;

                    for (let nextNeuron = 0; nextNeuron < nextCount; nextNeuron++) {
                        error += nextLayer.weights[nextNeuron][neuron] *
                            nextDeltas[nextNeuron];
                    }

                    current[neuron] = error * this.activationDerivative(
                        cache.zValues[layerIndex][neuron],
                        cache.activations[layerIndex + 1][neuron],
                        activation
                    );
                }

                deltas[layerIndex] = current;
            }

            return deltas;
        }

        backpropagation(inputs, layers, target) {
            this.numberArray(target, "Target");

            const cache = this.forwardWithCache(inputs, layers);
            const predictions = cache.predictions;
            const deltas = this.computeDeltas(layers, cache, target);
            const layerCount = layers.length;

            const weightGradients = new Array(layerCount);
            const biasGradients = new Array(layerCount);

            for (let layerIndex = 0; layerIndex < layerCount; layerIndex++) {
                const previousOutputs = cache.activations[layerIndex];
                const count = layers[layerIndex].weights.length;
                const layerWeightGradients = new Array(count);
                const layerBiasGradients = new Array(count);

                for (let neuron = 0; neuron < count; neuron++) {
                    const delta = deltas[layerIndex][neuron];
                    const neuronGradients = new Array(previousOutputs.length);

                    for (let i = 0; i < previousOutputs.length; i++) {
                        neuronGradients[i] = delta * previousOutputs[i];
                    }

                    layerWeightGradients[neuron] = neuronGradients;
                    layerBiasGradients[neuron] = delta;
                }

                weightGradients[layerIndex] = layerWeightGradients;
                biasGradients[layerIndex] = layerBiasGradients;
            }

            return {
                predictions,
                loss: this.mse(target, predictions),
                weightGradients,
                biasGradients
            };
        }

        // ==================================================
        // GRADIENT DESCENT AND DATASET TRAINING
        // ==================================================

        trainOne(inputs, layers, target, learningRate) {
            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }

            const result = this.backpropagation(inputs, layers, target);
            const updatedLayers = this.copyLayers(layers);

            for (let layerIndex = 0; layerIndex < updatedLayers.length; layerIndex++) {
                const layer = updatedLayers[layerIndex];

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const row = layer.weights[neuron];
                    const gradients = result.weightGradients[layerIndex][neuron];

                    for (let w = 0; w < row.length; w++) {
                        row[w] -= learningRate * gradients[w];
                    }

                    layer.biases[neuron] -=
                        learningRate * result.biasGradients[layerIndex][neuron];
                }
            }

            this.validateLayers(updatedLayers, inputs.length);

            return {
                updatedLayers,
                predictions: result.predictions,
                loss: result.loss,
                weightGradients: result.weightGradients,
                biasGradients: result.biasGradients,
                learningRate
            };
        }

        // One SGD step applied directly to `layers` (no copies, no gradient
        // arrays). Deltas are fully computed before any weight changes.
        sgdStepInPlace(inputs, layers, target, learningRate) {
            const cache = this.forwardWithCacheUnchecked(inputs, layers);
            const deltas = this.computeDeltas(layers, cache, target);

            for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
                const layer = layers[layerIndex];
                const previousOutputs = cache.activations[layerIndex];
                const n = previousOutputs.length;

                for (let neuron = 0; neuron < layer.weights.length; neuron++) {
                    const delta = deltas[layerIndex][neuron];
                    const row = layer.weights[neuron];

                    for (let i = 0; i < n; i++) {
                        row[i] -= learningRate * (delta * previousOutputs[i]);
                    }

                    layer.biases[neuron] -= learningRate * delta;
                }
            }
        }

        evaluateDataset(layers, examples) {
            let totalLoss = 0;

            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];
                totalLoss += this.mseUnchecked(
                    example.target,
                    this.forwardUnchecked(example.inputs, layers)
                );
            }

            return totalLoss / examples.length;
        }

        validateDataset(layers, examples) {
            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            for (let i = 0; i < examples.length; i++) {
                const example = examples[i];

                if (!example || typeof example !== "object") {
                    throw new Error("Example " + i + " is invalid.");
                }

                this.numberArray(example.inputs, "Example " + i + " inputs");
                this.numberArray(example.target, "Example " + i + " target");

                if (this.forward(example.inputs, layers).length !== example.target.length) {
                    throw new Error("Example " + i +
                        " target size does not match the network output.");
                }
            }
        }

        trainOnDataset(layers, examples, epochs, learningRate) {
            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error("Epochs must be a whole number from 1 to 10000.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }

            if (!Array.isArray(examples) || examples.length === 0) {
                throw new Error("Examples must be a non-empty array.");
            }

            const currentLayers = this.copyLayers(layers);
            this.validateDataset(currentLayers, examples);

            const initialLoss = this.evaluateDataset(currentLayers, examples);
            const lossHistory = [];
            const inputCount = examples[0].inputs.length;

            for (let epoch = 0; epoch < epochs; epoch++) {
                for (let i = 0; i < examples.length; i++) {
                    this.sgdStepInPlace(
                        examples[i].inputs,
                        currentLayers,
                        examples[i].target,
                        learningRate
                    );
                }

                // One full validation per epoch (catches NaN / Infinity weights).
                this.validateLayers(currentLayers, inputCount);

                const epochLoss = this.evaluateDataset(currentLayers, examples);

                if (!Number.isFinite(epochLoss)) {
                    throw new Error("Training produced an invalid loss.");
                }

                lossHistory.push(epochLoss);
            }

            return {
                trainedLayers: currentLayers,
                epochs,
                learningRate,
                examplesTrained: examples.length * epochs,
                initialLoss,
                finalLoss: lossHistory[lossHistory.length - 1],
                lossHistory
            };
        }

        // ==================================================
        // TEXT TOKENIZER AND VOCABULARY
        // ==================================================

        get specialTokens() {
            return ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
        }

        tokenize(text) {
            if (typeof text !== "string") {
                throw new Error("Text must be a string.");
            }

            const normalized = text.normalize("NFKC").toLowerCase();

            return normalized.match(
                /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu
            ) || [];
        }

        validateVocabulary(vocabulary) {
            if (vocabulary && typeof vocabulary === "object" &&
                this._validVocabs.has(vocabulary)) {
                return true;
            }

            if (!vocabulary || typeof vocabulary !== "object" ||
                !Array.isArray(vocabulary.tokens)) {
                throw new Error('Vocabulary must look like {"tokens":[...]} .');
            }

            const special = this.specialTokens;

            if (vocabulary.tokens.length < special.length) {
                throw new Error("Vocabulary is missing special tokens.");
            }

            for (let i = 0; i < special.length; i++) {
                if (vocabulary.tokens[i] !== special[i]) {
                    throw new Error("Vocabulary special tokens must occupy IDs 0 through 3.");
                }
            }

            const seen = new Set();

            for (const token of vocabulary.tokens) {
                if (typeof token !== "string" || token.length === 0) {
                    throw new Error("Vocabulary tokens must be non-empty strings.");
                }

                if (seen.has(token)) {
                    throw new Error("Vocabulary contains a duplicate token: " + token);
                }

                seen.add(token);
            }

            this._validVocabs.add(vocabulary);
            this._vocabMaps.set(vocabulary, new Map(
                vocabulary.tokens.map((token, id) => [token, id])
            ));

            return true;
        }

        // token -> id lookup table, built once per vocabulary object.
        vocabularyMap(vocabulary) {
            this.validateVocabulary(vocabulary);
            return this._vocabMaps.get(vocabulary);
        }

        createVocabularyFromText(text) {
            const tokens = this.specialTokens.slice();
            const seen = new Set(tokens);

            for (const word of this.tokenize(text)) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }

            return {tokens};
        }

        addTextToVocabulary(text, vocabulary) {
            this.validateVocabulary(vocabulary);

            const tokens = vocabulary.tokens.slice();
            const seen = new Set(tokens);

            for (const word of this.tokenize(text)) {
                if (!seen.has(word)) {
                    tokens.push(word);
                    seen.add(word);
                }
            }

            return {tokens};
        }

        getTokenID(token, vocabulary) {
            const id = this.vocabularyMap(vocabulary).get(token);
            return id === undefined ? 1 : id;
        }

        encodeTextToIDs(text, vocabulary) {
            const map = this.vocabularyMap(vocabulary);
            const words = this.tokenize(text);
            const ids = new Array(words.length + 2);

            ids[0] = 2;
            for (let i = 0; i < words.length; i++) {
                const id = map.get(words[i]);
                ids[i + 1] = id === undefined ? 1 : id;
            }
            ids[words.length + 1] = 3;

            return ids;
        }

        decodeIDsToText(ids, vocabulary) {
            this.validateVocabulary(vocabulary);

            if (!Array.isArray(ids)) {
                throw new Error("Token IDs must be an array.");
            }

            const output = [];

            for (const id of ids) {
                if (!Number.isInteger(id)) {
                    throw new Error("Every token ID must be a whole number.");
                }

                if (id < 0 || id >= vocabulary.tokens.length) {
                    throw new Error("Token ID " + id + " is outside the vocabulary.");
                }

                const token = vocabulary.tokens[id];

                if (token === "<PAD>" || token === "<BOS>") continue;
                if (token === "<EOS>") break;

                output.push(token);
            }

            return output.join(" ")
                .replace(/\s+([,.;:!?%])/gu, "$1")
                .replace(/([([{])\s+/gu, "$1")
                .replace(/\s+([)\]}])/gu, "$1");
        }

        // ==================================================
        // EMBEDDINGS
        // ==================================================

        validateEmbeddings(table) {
            if (table && typeof table === "object" && this._validEmbeddings.has(table)) {
                return true;
            }

            if (!table || typeof table !== "object" ||
                !Array.isArray(table.values)) {
                throw new Error('Embedding table must contain a "values" array.');
            }

            if (!Number.isInteger(table.vocabularySize) || table.vocabularySize < 1) {
                throw new Error("Embedding vocabularySize must be a positive whole number.");
            }

            if (!Number.isInteger(table.dimensions) || table.dimensions < 1) {
                throw new Error("Embedding dimensions must be a positive whole number.");
            }

            if (!Array.isArray(table.tokens) ||
                table.tokens.length !== table.vocabularySize) {
                throw new Error("Embedding table must store one token name per row.");
            }

            if (table.values.length !== table.vocabularySize) {
                throw new Error("Embedding row count must equal vocabularySize.");
            }

            for (let i = 0; i < table.tokens.length; i++) {
                if (typeof table.tokens[i] !== "string" ||
                    table.tokens[i].length === 0) {
                    throw new Error("Embedding table token names must be non-empty strings.");
                }
            }

            for (let row = 0; row < table.values.length; row++) {
                const values = table.values[row];

                if (!Array.isArray(values) || values.length !== table.dimensions) {
                    throw new Error("Embedding row " + row + " has the wrong dimensions.");
                }

                for (let d = 0; d < values.length; d++) {
                    const value = values[d];
                    if (typeof value !== "number" || !Number.isFinite(value)) {
                        throw new Error("Embedding values must be finite numbers.");
                    }
                }
            }

            this._validEmbeddings.add(table);
            return true;
        }

        createEmbeddingTable(vocabulary, dimensions, seed) {
            this.validateVocabulary(vocabulary);

            if (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > 256) {
                throw new Error("Embedding dimensions must be a whole number from 1 to 256.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const vocabularySize = vocabulary.tokens.length;

            if (vocabularySize * dimensions > 2000000) {
                throw new Error("Embedding table is too large.");
            }

            const random = this.seededRandom(seed);
            const limit = Math.sqrt(3 / dimensions);
            const values = new Array(vocabularySize);

            for (let token = 0; token < vocabularySize; token++) {
                const vector = new Array(dimensions);

                for (let d = 0; d < dimensions; d++) {
                    vector[d] = token === 0 ? 0 : (random() * 2 - 1) * limit;
                }

                values[token] = vector;
            }

            return {
                vocabularySize,
                dimensions,
                tokens: vocabulary.tokens.slice(),
                values
            };
        }

        extendEmbeddingTable(table, vocabulary, seed) {
            this.validateEmbeddings(table);
            this.validateVocabulary(vocabulary);

            if (vocabulary.tokens.length < table.vocabularySize) {
                throw new Error("The new vocabulary cannot be shorter than the existing embedding table.");
            }

            for (let i = 0; i < table.vocabularySize; i++) {
                if (vocabulary.tokens[i] !== table.tokens[i]) {
                    throw new Error("Vocabulary order changed. Existing token IDs must not be rearranged.");
                }
            }

            const expanded = this.createEmbeddingTable(
                vocabulary,
                table.dimensions,
                seed
            );

            for (let i = 0; i < table.vocabularySize; i++) {
                expanded.values[i] = table.values[i].slice();
            }

            return expanded;
        }

        lookupEmbeddingVectors(tokenIDs, table) {
            this.validateEmbeddings(table);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            return tokenIDs.map(id => {
                if (!Number.isInteger(id)) {
                    throw new Error("Token IDs must be whole numbers.");
                }

                if (id < 0 || id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }

                return table.values[id].slice();
            });
        }

        averageEmbeddingVectors(tokenIDs, table) {
            const vectors = this.lookupEmbeddingVectors(tokenIDs, table);
            const result = new Array(table.dimensions).fill(0);

            for (const vector of vectors) {
                for (let d = 0; d < table.dimensions; d++) {
                    result[d] += vector[d];
                }
            }

            for (let d = 0; d < result.length; d++) {
                result[d] /= vectors.length;
            }

            return result;
        }

        updateEmbeddingTable(table, tokenIDs, gradients, learningRate) {
            this.validateEmbeddings(table);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            if (!Array.isArray(gradients) || gradients.length !== tokenIDs.length) {
                throw new Error("There must be one gradient vector per token ID.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate < 0) {
                throw new Error("Learning rate must be a finite, nonnegative number.");
            }

            const updated = {
                vocabularySize: table.vocabularySize,
                dimensions: table.dimensions,
                tokens: table.tokens.slice(),
                values: table.values.map(row => row.slice())
            };

            for (let i = 0; i < tokenIDs.length; i++) {
                const id = tokenIDs[i];

                if (!Number.isInteger(id) || id < 0 ||
                    id >= table.vocabularySize) {
                    throw new Error("Token ID " + id + " is outside the embedding table.");
                }

                const gradient = gradients[i];

                if (!Array.isArray(gradient) ||
                    gradient.length !== table.dimensions) {
                    throw new Error("Gradient " + i + " has the wrong dimensions.");
                }

                for (let d = 0; d < table.dimensions; d++) {
                    if (typeof gradient[d] !== "number" ||
                        !Number.isFinite(gradient[d])) {
                        throw new Error("Gradient values must be finite numbers.");
                    }

                    // The padding token remains zero.
                    if (id !== 0) {
                        updated.values[id][d] -= learningRate * gradient[d];
                    }
                }
            }

            this.validateEmbeddings(updated);
            return updated;
        }

        // ==================================================
        // RECURRENT SEQUENCE MODEL (GRU)
        // ==================================================

        // Stable sigmoid used by the GRU gates.
        sigmoidValue(value) {
            return sig(value);
        }

        // Validate the matrices shared by every GRU model.
        validateSequenceModel(model) {
            if (model && typeof model === "object" && this._validModels.has(model)) {
                return true;
            }

            if (!model || model.type !== "myai-gru-v1" || model.modelVersion !== 2) {
                if (model && model.type === "myai-rnn-v1") {
                    throw new Error("This is an older RNN model. Run the update sequence model block once to convert it to a GRU before training or generating responses.");
                }
                throw new Error("This is not a supported My AI GRU sequence model.");
            }

            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;

            if (!Number.isInteger(V) || V < 4 ||
                !Number.isInteger(E) || E < 1 ||
                !Number.isInteger(H) || H < 1) {
                throw new Error("GRU model dimensions are invalid.");
            }

            if (!Array.isArray(model.tokens) || model.tokens.length !== V) {
                throw new Error("Model vocabulary size does not match its tokens.");
            }

            const checkMatrix = (matrix, rows, columns, name) => {
                if (!Array.isArray(matrix) || matrix.length !== rows) {
                    throw new Error(name + " has the wrong row count.");
                }

                for (let r = 0; r < rows; r++) {
                    const row = matrix[r];

                    if (!Array.isArray(row) || row.length !== columns) {
                        throw new Error(name + " has the wrong column count.");
                    }

                    for (let c = 0; c < columns; c++) {
                        const value = row[c];
                        if (typeof value !== "number" || !Number.isFinite(value)) {
                            throw new Error(name + " contains an invalid number.");
                        }
                    }
                }
            };

            const checkVector = (vector, length, name) => {
                if (!Array.isArray(vector) || vector.length !== length) {
                    throw new Error(name + " has the wrong length.");
                }

                for (let i = 0; i < length; i++) {
                    const value = vector[i];
                    if (typeof value !== "number" || !Number.isFinite(value)) {
                        throw new Error(name + " contains an invalid number.");
                    }
                }
            };

            checkMatrix(model.embeddings, V, E, "Embeddings");
            checkMatrix(model.updateInputWeights, H, E, "Update-gate input weights");
            checkMatrix(model.updateRecurrentWeights, H, H, "Update-gate recurrent weights");
            checkVector(model.updateBiases, H, "Update-gate biases");
            checkMatrix(model.resetInputWeights, H, E, "Reset-gate input weights");
            checkMatrix(model.resetRecurrentWeights, H, H, "Reset-gate recurrent weights");
            checkVector(model.resetBiases, H, "Reset-gate biases");
            checkMatrix(model.candidateInputWeights, H, E, "Candidate input weights");
            checkMatrix(model.candidateRecurrentWeights, H, H, "Candidate recurrent weights");
            checkVector(model.candidateBiases, H, "Candidate biases");
            checkMatrix(model.outputWeights, V, H, "Output weights");
            checkVector(model.outputBiases, V, "Output biases");

            for (let i = 0; i < model.tokens.length; i++) {
                if (typeof model.tokens[i] !== "string" || model.tokens[i].length === 0) {
                    throw new Error("Model contains an invalid vocabulary token at ID " + i + ".");
                }
            }

            this._validModels.add(model);
            return true;
        }

        // A checked validator for the previous vanilla-RNN format.
        // It is used only by the one-time RNN-to-GRU conversion path.
        validateLegacyRNNModel(model) {
            if (!model || model.type !== "myai-rnn-v1") {
                throw new Error("The model is neither a supported GRU nor a legacy RNN.");
            }

            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;

            if (!Number.isInteger(V) || V < 4 ||
                !Number.isInteger(E) || E < 1 ||
                !Number.isInteger(H) || H < 1) {
                throw new Error("Legacy RNN model dimensions are invalid.");
            }

            const checkMatrix = (matrix, rows, columns, name) => {
                if (!Array.isArray(matrix) || matrix.length !== rows) {
                    throw new Error(name + " has the wrong row count.");
                }
                for (const row of matrix) {
                    if (!Array.isArray(row) || row.length !== columns ||
                        row.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                        throw new Error(name + " contains an invalid row.");
                    }
                }
            };

            if (!Array.isArray(model.tokens) || model.tokens.length !== V) {
                throw new Error("Legacy RNN token list is invalid.");
            }

            checkMatrix(model.embeddings, V, E, "Legacy embeddings");
            checkMatrix(model.inputWeights, H, E, "Legacy input weights");
            checkMatrix(model.recurrentWeights, H, H, "Legacy recurrent weights");
            checkMatrix(model.outputWeights, V, H, "Legacy output weights");

            if (!Array.isArray(model.hiddenBiases) || model.hiddenBiases.length !== H ||
                model.hiddenBiases.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                throw new Error("Legacy hidden biases are invalid.");
            }

            if (!Array.isArray(model.outputBiases) || model.outputBiases.length !== V ||
                model.outputBiases.some(value => typeof value !== "number" || !Number.isFinite(value))) {
                throw new Error("Legacy output biases are invalid.");
            }

            return true;
        }

        // Performs one GRU recurrence on nested-array models.
        // (Kept for compatibility; the fast paths below use gruStepFlat.)
        gruForwardStep(embedding, previousHidden, model) {
            const H = model.hiddenSize;
            const E = model.embeddingDimensions;
            const update = new Array(H);
            const reset = new Array(H);
            const candidate = new Array(H);
            const hidden = new Array(H);
            const resetHidden = new Array(H);

            for (let h = 0; h < H; h++) {
                let updateValue = model.updateBiases[h];
                let resetValue = model.resetBiases[h];

                for (let e = 0; e < E; e++) {
                    updateValue += model.updateInputWeights[h][e] * embedding[e];
                    resetValue += model.resetInputWeights[h][e] * embedding[e];
                }

                for (let j = 0; j < H; j++) {
                    updateValue += model.updateRecurrentWeights[h][j] * previousHidden[j];
                    resetValue += model.resetRecurrentWeights[h][j] * previousHidden[j];
                }

                update[h] = this.sigmoidValue(updateValue);
                reset[h] = this.sigmoidValue(resetValue);
                resetHidden[h] = reset[h] * previousHidden[h];
            }

            for (let h = 0; h < H; h++) {
                let candidateValue = model.candidateBiases[h];

                for (let e = 0; e < E; e++) {
                    candidateValue += model.candidateInputWeights[h][e] * embedding[e];
                }

                for (let j = 0; j < H; j++) {
                    candidateValue += model.candidateRecurrentWeights[h][j] * resetHidden[j];
                }

                candidate[h] = Math.tanh(candidateValue);
                hidden[h] = update[h] * previousHidden[h] +
                    (1 - update[h]) * candidate[h];
            }

            return {hidden, update, reset, candidate, resetHidden};
        }

        // --------------------------------------------------
        // Flat (typed-array) engine used by every hot path
        // --------------------------------------------------

        // Packs a nested model into Float64Arrays (row-major).
        flattenModel(model) {
            const V = model.vocabularySize;
            const E = model.embeddingDimensions;
            const H = model.hiddenSize;

            const pack = (matrix, rows, columns) => {
                const array = new Float64Array(rows * columns);
                for (let r = 0; r < rows; r++) {
                    const row = matrix[r];
                    const offset = r * columns;
                    for (let c = 0; c < columns; c++) array[offset + c] = row[c];
                }
                return array;
            };

            return {
                V, E, H,
                emb: pack(model.embeddings, V, E),
                uW: pack(model.updateInputWeights, H, E),
                uR: pack(model.updateRecurrentWeights, H, H),
                uB: Float64Array.from(model.updateBiases),
                rW: pack(model.resetInputWeights, H, E),
                rR: pack(model.resetRecurrentWeights, H, H),
                rB: Float64Array.from(model.resetBiases),
                cW: pack(model.candidateInputWeights, H, E),
                cR: pack(model.candidateRecurrentWeights, H, H),
                cB: Float64Array.from(model.candidateBiases),
                oW: pack(model.outputWeights, V, H),
                oB: Float64Array.from(model.outputBiases)
            };
        }

        cloneFlat(flat) {
            const copy = {V: flat.V, E: flat.E, H: flat.H};
            for (const key of ["emb", "uW", "uR", "uB", "rW", "rR", "rB",
                "cW", "cR", "cB", "oW", "oB"]) {
                copy[key] = flat[key].slice();
            }
            return copy;
        }

        // Validated + flattened model, cached per model object.
        getFlat(model) {
            let flat = this._flatCache.get(model);

            if (!flat) {
                this.validateSequenceModel(model);
                flat = this.flattenModel(model);
                this._flatCache.set(model, flat);
            }

            return flat;
        }

        // Must be called after ANY in-place change to a model object: drops its
        // validation flag, its flattened copy, and any parsed-JSON cache entry
        // that still points at it.
        invalidateModelCaches(model) {
            this._validModels.delete(model);
            this._flatCache.delete(model);

            for (const [name, entry] of this._parseCache.entries()) {
                if (entry.value === model) this._parseCache.delete(name);
            }
        }

        // Writes flat parameters back into nested arrays on `target`.
        writeFlatToModel(flat, target) {
            const unpack = (array, rows, columns) => {
                const out = new Array(rows);
                for (let r = 0; r < rows; r++) {
                    out[r] = Array.from(array.subarray(r * columns, (r + 1) * columns));
                }
                return out;
            };

            const V = flat.V, E = flat.E, H = flat.H;

            target.embeddings = unpack(flat.emb, V, E);
            target.updateInputWeights = unpack(flat.uW, H, E);
            target.updateRecurrentWeights = unpack(flat.uR, H, H);
            target.updateBiases = Array.from(flat.uB);
            target.resetInputWeights = unpack(flat.rW, H, E);
            target.resetRecurrentWeights = unpack(flat.rR, H, H);
            target.resetBiases = Array.from(flat.rB);
            target.candidateInputWeights = unpack(flat.cW, H, E);
            target.candidateRecurrentWeights = unpack(flat.cR, H, H);
            target.candidateBiases = Array.from(flat.cB);
            target.outputWeights = unpack(flat.oW, V, H);
            target.outputBiases = Array.from(flat.oB);
            return target;
        }

        // Buffers holding `steps` time steps of GRU state.
        createStepBuffers(H, steps) {
            const size = steps * H;
            return {
                Hs: new Float64Array(size),
                Z: new Float64Array(size),
                R: new Float64Array(size),
                N: new Float64Array(size),
                RH: new Float64Array(size),
                zero: new Float64Array(H)
            };
        }

        // One GRU step for slot `t` of `ws`. The previous hidden state is read
        // from hPrev[pOff .. pOff+H) and must not overlap slot `t`.
        gruStepFlat(f, tokenID, hPrev, pOff, ws, t) {
            const H = f.H, E = f.E;
            const eo = tokenID * E;
            const base = t * H;
            const emb = f.emb, uW = f.uW, uR = f.uR, uB = f.uB;
            const rW = f.rW, rR = f.rR, rB = f.rB;
            const cW = f.cW, cR = f.cR, cB = f.cB;
            const Z = ws.Z, R = ws.R, N = ws.N, RH = ws.RH, Hs = ws.Hs;

            for (let h = 0; h < H; h++) {
                let uv = uB[h];
                let rv = rB[h];
                const we = h * E;
                const wh = h * H;

                for (let e = 0; e < E; e++) {
                    const x = emb[eo + e];
                    uv += uW[we + e] * x;
                    rv += rW[we + e] * x;
                }

                for (let j = 0; j < H; j++) {
                    const p = hPrev[pOff + j];
                    uv += uR[wh + j] * p;
                    rv += rR[wh + j] * p;
                }

                const z = sig(uv);
                const r = sig(rv);
                Z[base + h] = z;
                R[base + h] = r;
                RH[base + h] = r * hPrev[pOff + h];
            }

            for (let h = 0; h < H; h++) {
                let cv = cB[h];
                const we = h * E;
                const wh = h * H;

                for (let e = 0; e < E; e++) cv += cW[we + e] * emb[eo + e];
                for (let j = 0; j < H; j++) cv += cR[wh + j] * RH[base + j];

                const n = Math.tanh(cv);
                const z = Z[base + h];
                N[base + h] = n;
                Hs[base + h] = z * hPrev[pOff + h] + (1 - z) * n;
            }
        }

        // logits[token] = outputBias + outputWeights . hidden (PAD/BOS skipped).
        logitsFlat(f, hArr, hOff, logits) {
            const V = f.V, H = f.H, oW = f.oW, oB = f.oB;

            for (let token = 0; token < V; token++) {
                if (token === 0 || token === 2) {
                    logits[token] = 0;
                    continue;
                }

                let score = oB[token];
                const o = token * H;
                for (let h = 0; h < H; h++) score += oW[o + h] * hArr[hOff + h];
                logits[token] = score;
            }
        }

        // Softmax over everything except PAD and BOS, written into `probs`.
        softmaxFlat(logits, probs, V) {
            let maximum = -Infinity;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                if (logits[i] > maximum) maximum = logits[i];
            }

            if (!Number.isFinite(maximum)) {
                throw new Error("Model generated an invalid output score.");
            }

            let total = 0;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) {
                    probs[i] = 0;
                    continue;
                }
                const value = Math.exp(logits[i] - maximum);
                probs[i] = value;
                total += value;
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            const inverseTotal = 1 / total;
            for (let i = 0; i < V; i++) probs[i] *= inverseTotal;
        }

        // -log(probability of `target`) without storing the whole distribution.
        crossEntropyFromLogits(logits, V, target) {
            let maximum = -Infinity;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                if (logits[i] > maximum) maximum = logits[i];
            }

            if (!Number.isFinite(maximum)) {
                throw new Error("Model generated an invalid output score.");
            }

            let total = 0;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                total += Math.exp(logits[i] - maximum);
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            const probability = Math.exp(logits[target] - maximum) * (1 / total);
            return -Math.log(Math.max(probability, 1e-12));
        }


        // --------------------------------------------------
        // Blocked output-layer kernels
        // --------------------------------------------------

        // --------------------------------------------------
        // WebAssembly SIMD support (optional, automatic fallback)
        // --------------------------------------------------
        async getWasmModule() {
            if (!this.useWasm) return null;
            if (this._wasmTried) return this._wasmModule;
            this._wasmTried = true;

            try {
                if (typeof WebAssembly === "undefined" || typeof atob !== "function") return null;
                const text = atob(WASM_KERNELS_BASE64);
                const bytes = new Uint8Array(text.length);
                for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
                // validate() is false when this browser has no SIMD support.
                if (!WebAssembly.validate(bytes)) return null;
                this._wasmModule = await WebAssembly.compile(bytes);
            } catch (error) {
                this._wasmModule = null;
            }

            return this._wasmModule;
        }

        // Moves the output layer's big arrays into WebAssembly memory (same
        // numbers, same typed-array API) and enables the SIMD kernels for
        // this training session. Returns true when the SIMD path is active.
        async attachWasm(flat, state) {
            try {
                const module = await this.getWasmModule();
                if (!module) return false;

                const V = flat.V, H = flat.H;
                const steps = state.dhOut.length / H;
                const counts = [V * H, V, V * H, V, steps * H, steps * H, 4 * V, 4 * H];
                const doubles = counts.reduce((a, b) => a + b, 0);
                const pages = Math.ceil((doubles * 8 + 4096) / 65536);
                if (pages > 16000) return false;

                const memory = new WebAssembly.Memory({initial: pages});
                const instance = await WebAssembly.instantiate(module, {env: {memory}});
                let pointer = 0;
                const take = n => {
                    const view = new Float64Array(memory.buffer, pointer, n);
                    pointer += n * 8;
                    return view;
                };

                const oW = take(V * H), oB = take(V), gO = take(V * H), gOB = take(V);
                const Hs = take(steps * H), dhOut = take(steps * H), buf = take(4 * V), X = take(4 * H);

                oW.set(flat.oW); flat.oW = oW;
                oB.set(flat.oB); flat.oB = oB;
                state.gO = gO;           // zero at the start of a session
                state.gOB = gOB;
                state.ws.Hs = Hs;
                state.dhOut = dhOut;
                this._blockBufs.set(state.logits, buf);

                flat.wasm = {
                    memory, X,
                    scores4: instance.exports.scores4,
                    grad4: instance.exports.grad4
                };
                return true;
            } catch (error) {
                return false;
            }
        }

        // --------------------------------------------------
        // Learning-rate schedule
        // --------------------------------------------------
        // Rate for update number `step` (0-based) out of `total`.
        learningRateAt(step, total, base, schedule, warmupSteps, minFraction) {
            if (schedule === "constant") return base;

            if (warmupSteps > 0 && step < warmupSteps) {
                return base * ((step + 1) / warmupSteps);
            }

            const span = Math.max(1, total - warmupSteps);
            const progress = Math.min(1, Math.max(0, (step - warmupSteps) / span));
            const factor = schedule === "linear"
                ? 1 - (1 - minFraction) * progress
                : minFraction + (1 - minFraction) * 0.5 * (1 + Math.cos(Math.PI * progress));

            return base * factor;
        }

        // Copy of everything that defines "the weights right now".
        snapshotTraining(flat, state) {
            const names = this.adamParameterNames;
            const copy = {params: {}, adam: null};

            for (const name of names) copy.params[name] = flat[name].slice();

            if (state.adam) {
                copy.adam = {step: state.adam.step, m: {}, v: {}};
                for (const name of names) {
                    copy.adam.m[name] = state.adam.m[name].slice();
                    copy.adam.v[name] = state.adam.v[name].slice();
                }
            }

            return copy;
        }

        // Writes a snapshot back in place (keeps the WebAssembly views).
        restoreTraining(copy, flat, state) {
            for (const name of this.adamParameterNames) {
                flat[name].set(copy.params[name]);

                if (copy.adam && state.adam) {
                    state.adam.m[name].set(copy.adam.m[name]);
                    state.adam.v[name].set(copy.adam.v[name]);
                }
            }

            if (copy.adam && state.adam) state.adam.step = copy.adam.step;
        }

        // Scratch space for scoring 4 positions at once (4 * V numbers),
        // one per `logits` array so concurrent jobs never share it.
        blockBufferFor(logits, V) {
            let buffer = this._blockBufs.get(logits);

            if (!buffer || buffer.length < 4 * V) {
                buffer = new Float64Array(4 * V);
                this._blockBufs.set(logits, buffer);
            }

            return buffer;
        }

        // Time steps that count toward the loss, in ascending order.
        collectTargets(T, mask, count) {
            const positions = new Int32Array(count);
            let n = 0;

            for (let t = 0; t < T; t++) {
                if (!mask || mask[t] === 1) positions[n++] = t;
            }

            return positions;
        }

        // Output scores for 4 hidden states (Hs offsets b0..b3):
        // buf[k * V + token] = outputBias + outputWeights . hidden_k.
        // Every score is summed in the same order as logitsFlat(), so the
        // numbers are bit-identical. PAD/BOS slots hold unused values.
        scoresBlock4(f, Hs, b0, b1, b2, b3, buf) {
            const V = f.V, H = f.H, oW = f.oW, oB = f.oB;
            const V2 = 2 * V, V3 = 3 * V;

            // SIMD path: interleave the 4 hidden states, then one call.
            const w = f.wasm;
            if (w && oW.buffer === w.memory.buffer && buf.buffer === w.memory.buffer) {
                const X = w.X;
                for (let h = 0; h < H; h++) {
                    const i = 4 * h;
                    X[i] = Hs[b0 + h]; X[i + 1] = Hs[b1 + h];
                    X[i + 2] = Hs[b2 + h]; X[i + 3] = Hs[b3 + h];
                }
                w.scores4(oW.byteOffset, oB.byteOffset, X.byteOffset, buf.byteOffset, V, H);
                return;
            }

            let t = 0;

            for (; t + 1 < V; t += 2) {
                const oa = t * H, ob = oa + H;
                const ba = oB[t], bb = oB[t + 1];
                let a0 = ba, a1 = ba, a2 = ba, a3 = ba;
                let c0 = bb, c1 = bb, c2 = bb, c3 = bb;

                for (let h = 0; h < H; h++) {
                    const x0 = Hs[b0 + h], x1 = Hs[b1 + h], x2 = Hs[b2 + h], x3 = Hs[b3 + h];
                    const wa = oW[oa + h], wb = oW[ob + h];
                    a0 += wa * x0; a1 += wa * x1; a2 += wa * x2; a3 += wa * x3;
                    c0 += wb * x0; c1 += wb * x1; c2 += wb * x2; c3 += wb * x3;
                }

                buf[t] = a0; buf[V + t] = a1; buf[V2 + t] = a2; buf[V3 + t] = a3;
                buf[t + 1] = c0; buf[V + t + 1] = c1; buf[V2 + t + 1] = c2; buf[V3 + t + 1] = c3;
            }

            if (t < V) {
                const o = t * H;
                const bias = oB[t];
                let a0 = bias, a1 = bias, a2 = bias, a3 = bias;

                for (let h = 0; h < H; h++) {
                    const w = oW[o + h];
                    a0 += w * Hs[b0 + h]; a1 += w * Hs[b1 + h];
                    a2 += w * Hs[b2 + h]; a3 += w * Hs[b3 + h];
                }

                buf[t] = a0; buf[V + t] = a1; buf[V2 + t] = a2; buf[V3 + t] = a3;
            }
        }

        // Like crossEntropyFromLogits, but reads the scores at buf[off ...].
        crossEntropyAt(buf, off, V, target) {
            let maximum = -Infinity;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                if (buf[off + i] > maximum) maximum = buf[off + i];
            }

            if (!Number.isFinite(maximum)) {
                throw new Error("Model generated an invalid output score.");
            }

            let total = 0;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                total += Math.exp(buf[off + i] - maximum);
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            const probability = Math.exp(buf[off + target] - maximum) * (1 / total);
            return -Math.log(Math.max(probability, 1e-12));
        }

        // Turns the scores at buf[off ...] into the softmax gradient
        // (probability - one-hot) in place. Returns the loss for `target`.
        // Same arithmetic as softmaxFlat() followed by the loss.
        softmaxDeltaInPlace(buf, off, V, target) {
            let maximum = -Infinity;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) continue;
                if (buf[off + i] > maximum) maximum = buf[off + i];
            }

            if (!Number.isFinite(maximum)) {
                throw new Error("Model generated an invalid output score.");
            }

            let total = 0;

            for (let i = 0; i < V; i++) {
                if (i === 0 || i === 2) {
                    buf[off + i] = 0;
                    continue;
                }
                const value = Math.exp(buf[off + i] - maximum);
                buf[off + i] = value;
                total += value;
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            const inverseTotal = 1 / total;
            for (let i = 0; i < V; i++) buf[off + i] *= inverseTotal;

            const loss = -Math.log(Math.max(buf[off + target], 1e-12));
            buf[off + target] -= 1;
            return loss;
        }

        // Output-layer backward pass for ONE position whose gradient is in
        // buf[0 .. V): adds to gO / gOB and to dhOut (gradient on the hidden
        // state, stored at the same offset as the state in Hs).
        outputGradBlock1(f, s, Hs, b, buf) {
            const V = f.V, H = f.H, oW = f.oW;
            const gO = s.gO, gOB = s.gOB, dh = s.dhOut;

            for (let token = 0; token < V; token++) {
                if (token === 0 || token === 2) continue;

                const d = buf[token];
                if (d === 0) continue;

                gOB[token] += d;
                const o = token * H;

                for (let h = 0; h < H; h++) {
                    gO[o + h] += d * Hs[b + h];
                    dh[b + h] += oW[o + h] * d;
                }
            }
        }

        // Same as outputGradBlock1 for 4 positions at once, two vocabulary
        // rows per pass. PAD/BOS rows have gradient 0, so they add nothing.
        outputGradBlock4(f, s, Hs, b0, b1, b2, b3, buf) {
            const V = f.V, H = f.H, oW = f.oW;
            const gO = s.gO, gOB = s.gOB, dh = s.dhOut;
            const V2 = 2 * V, V3 = 3 * V;

            const w = f.wasm;
            if (w && oW.buffer === w.memory.buffer && gO.buffer === w.memory.buffer &&
                dh.buffer === w.memory.buffer && Hs.buffer === w.memory.buffer &&
                buf.buffer === w.memory.buffer) {
                const hp = Hs.byteOffset, dp = dh.byteOffset;
                w.grad4(oW.byteOffset, gO.byteOffset, gOB.byteOffset,
                    hp + b0 * 8, hp + b1 * 8, hp + b2 * 8, hp + b3 * 8,
                    dp + b0 * 8, dp + b1 * 8, dp + b2 * 8, dp + b3 * 8,
                    buf.byteOffset, V, H);
                return;
            }

            let t = 0;

            for (; t + 1 < V; t += 2) {
                const a0 = buf[t], a1 = buf[V + t], a2 = buf[V2 + t], a3 = buf[V3 + t];
                const c0 = buf[t + 1], c1 = buf[V + t + 1], c2 = buf[V2 + t + 1], c3 = buf[V3 + t + 1];

                gOB[t] = gOB[t] + a0 + a1 + a2 + a3;
                gOB[t + 1] = gOB[t + 1] + c0 + c1 + c2 + c3;

                const oa = t * H, ob = oa + H;

                for (let h = 0; h < H; h++) {
                    const x0 = Hs[b0 + h], x1 = Hs[b1 + h], x2 = Hs[b2 + h], x3 = Hs[b3 + h];
                    const wa = oW[oa + h], wb = oW[ob + h];

                    gO[oa + h] += a0 * x0 + a1 * x1 + a2 * x2 + a3 * x3;
                    gO[ob + h] += c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;

                    dh[b0 + h] += wa * a0 + wb * c0;
                    dh[b1 + h] += wa * a1 + wb * c1;
                    dh[b2 + h] += wa * a2 + wb * c2;
                    dh[b3 + h] += wa * a3 + wb * c3;
                }
            }

            if (t < V) {
                const a0 = buf[t], a1 = buf[V + t], a2 = buf[V2 + t], a3 = buf[V3 + t];
                gOB[t] = gOB[t] + a0 + a1 + a2 + a3;
                const o = t * H;

                for (let h = 0; h < H; h++) {
                    const w = oW[o + h];
                    gO[o + h] += a0 * Hs[b0 + h] + a1 * Hs[b1 + h] + a2 * Hs[b2 + h] + a3 * Hs[b3 + h];
                    dh[b0 + h] += w * a0; dh[b1 + h] += w * a1;
                    dh[b2 + h] += w * a2; dh[b3 + h] += w * a3;
                }
            }
        }

        // --------------------------------------------------
        // Deferred GRU weight gradients
        // --------------------------------------------------
        // Adds the recurrent-matrix gradients of time steps t .. t+n-1
        // (n <= 4, t >= 1). gate*pre[t][h] x previous hidden state [j].
        // Missing steps point at an all-zero gate slot and add exactly 0.
        recurrentGradBlock(s, Hs, RH, H, t, n) {
            const GU = s.GU, GR = s.GR, GC = s.GC;
            const gUR = s.gUR, gRR = s.gRR, gCR = s.gCR;
            const zeroSlot = s.zeroSlot;

            const g0 = t * H, p0 = (t - 1) * H;
            const g1 = n > 1 ? (t + 1) * H : zeroSlot, p1 = n > 1 ? t * H : 0;
            const g2 = n > 2 ? (t + 2) * H : zeroSlot, p2 = n > 2 ? (t + 1) * H : 0;
            const g3 = n > 3 ? (t + 3) * H : zeroSlot, p3 = n > 3 ? (t + 2) * H : 0;
            const q1 = n > 1 ? g1 : 0, q2 = n > 2 ? g2 : 0, q3 = n > 3 ? g3 : 0;

            for (let h = 0; h < H; h++) {
                const u0 = GU[g0 + h], u1 = GU[g1 + h], u2 = GU[g2 + h], u3 = GU[g3 + h];
                const r0 = GR[g0 + h], r1 = GR[g1 + h], r2 = GR[g2 + h], r3 = GR[g3 + h];
                const c0 = GC[g0 + h], c1 = GC[g1 + h], c2 = GC[g2 + h], c3 = GC[g3 + h];
                const wh = h * H;

                for (let j = 0; j < H; j++) {
                    const x0 = Hs[p0 + j], x1 = Hs[p1 + j], x2 = Hs[p2 + j], x3 = Hs[p3 + j];
                    gUR[wh + j] += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3;
                    gRR[wh + j] += r0 * x0 + r1 * x1 + r2 * x2 + r3 * x3;
                    gCR[wh + j] += c0 * RH[g0 + j] + c1 * RH[q1 + j] + c2 * RH[q2 + j] + c3 * RH[q3 + j];
                }
            }
        }

        // Adds the input-matrix gradients for up to 4 steps listed in
        // steps[i ..], each of which has a real (non-PAD) input token.
        inputGradBlock(s, f, tokenIDs, steps, i, n) {
            const H = f.H, E = f.E, emb = f.emb;
            const GU = s.GU, GR = s.GR, GC = s.GC;
            const gUW = s.gUW, gRW = s.gRW, gCW = s.gCW;
            const zeroSlot = s.zeroSlot;

            const t0 = steps[i];
            const g0 = t0 * H, e0 = tokenIDs[t0] * E;
            let g1 = zeroSlot, g2 = zeroSlot, g3 = zeroSlot;
            let e1 = 0, e2 = 0, e3 = 0;

            if (n > 1) { const t = steps[i + 1]; g1 = t * H; e1 = tokenIDs[t] * E; }
            if (n > 2) { const t = steps[i + 2]; g2 = t * H; e2 = tokenIDs[t] * E; }
            if (n > 3) { const t = steps[i + 3]; g3 = t * H; e3 = tokenIDs[t] * E; }

            for (let h = 0; h < H; h++) {
                const u0 = GU[g0 + h], u1 = GU[g1 + h], u2 = GU[g2 + h], u3 = GU[g3 + h];
                const r0 = GR[g0 + h], r1 = GR[g1 + h], r2 = GR[g2 + h], r3 = GR[g3 + h];
                const c0 = GC[g0 + h], c1 = GC[g1 + h], c2 = GC[g2 + h], c3 = GC[g3 + h];
                const we = h * E;

                for (let e = 0; e < E; e++) {
                    const x0 = emb[e0 + e], x1 = emb[e1 + e], x2 = emb[e2 + e], x3 = emb[e3 + e];
                    gUW[we + e] += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3;
                    gRW[we + e] += r0 * x0 + r1 * x1 + r2 * x2 + r3 * x3;
                    gCW[we + e] += c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
                }
            }
        }

        // Creates a GRU from the supplied vocabulary and embedding table.
        initializeSequenceModel(vocabulary, embeddingTable, hiddenSize, seed) {
            this.validateVocabulary(vocabulary);
            this.validateEmbeddings(embeddingTable);

            if (embeddingTable.vocabularySize !== vocabulary.tokens.length) {
                throw new Error("Vocabulary and embedding table sizes do not match.");
            }

            for (let i = 0; i < vocabulary.tokens.length; i++) {
                if (embeddingTable.tokens[i] !== vocabulary.tokens[i]) {
                    throw new Error("Vocabulary and embedding token order do not match.");
                }
            }

            if (!Number.isInteger(hiddenSize) || hiddenSize < 1 || hiddenSize > 256) {
                throw new Error("Hidden size must be a whole number from 1 to 256.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const V = vocabulary.tokens.length;
            const E = embeddingTable.dimensions;
            const H = hiddenSize;

            if (V * H + 3 * H * H + 3 * H * E > 2000000) {
                throw new Error("GRU model is too large for this browser project.");
            }

            const random = this.seededRandom(seed);
            const inputLimit = Math.sqrt(1 / E);
            const recurrentLimit = Math.sqrt(1 / H);
            const outputLimit = Math.sqrt(1 / H);

            const makeMatrix = (rows, columns, limit) => {
                const matrix = new Array(rows);
                for (let r = 0; r < rows; r++) {
                    const row = new Array(columns);
                    for (let c = 0; c < columns; c++) {
                        row[c] = (random() * 2 - 1) * limit;
                    }
                    matrix[r] = row;
                }
                return matrix;
            };

            const model = {
                type: "myai-gru-v1",
                modelVersion: 2,
                cellType: "GRU",
                identity: {name: "GEF"},
                vocabularySize: V,
                embeddingDimensions: E,
                hiddenSize: H,
                tokens: vocabulary.tokens.slice(),
                embeddings: embeddingTable.values.map(row => row.slice()),

                updateInputWeights: makeMatrix(H, E, inputLimit),
                updateRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                updateBiases: new Array(H).fill(0),

                resetInputWeights: makeMatrix(H, E, inputLimit),
                resetRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                resetBiases: new Array(H).fill(0),

                candidateInputWeights: makeMatrix(H, E, inputLimit),
                candidateRecurrentWeights: makeMatrix(H, H, recurrentLimit),
                candidateBiases: new Array(H).fill(0),

                outputWeights: makeMatrix(V, H, outputLimit),
                outputBiases: new Array(V).fill(0)
            };

            model.embeddings[0] = new Array(E).fill(0);
            this.validateSequenceModel(model);
            return model;
        }

        // Upgrades a legacy vanilla RNN or synchronizes an existing GRU after
        // vocabulary growth. Existing learned embeddings/output rows are retained.
        synchronizeSequenceModel(model, vocabulary, embeddingTable, seed) {
            this.validateVocabulary(vocabulary);
            this.validateEmbeddings(embeddingTable);

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            let baseModel;
            let wasLegacyRNN = false;

            if (model && model.type === "myai-rnn-v1") {
                this.validateLegacyRNNModel(model);
                wasLegacyRNN = true;

                const H = model.hiddenSize;
                const E = model.embeddingDimensions;
                const zeroMatrix = (rows, columns) =>
                    Array.from({length: rows}, () => new Array(columns).fill(0));

                // The legacy RNN's input/recurrent weights become the GRU's
                // candidate branch. z≈0 and r≈1 initially reproduce its behavior.
                baseModel = {
                    type: "myai-gru-v1",
                    modelVersion: 2,
                    cellType: "GRU",
                    identity: model.identity && typeof model.identity === "object"
                        ? JSON.parse(JSON.stringify(model.identity))
                        : {name: "GEF"},
                    vocabularySize: model.vocabularySize,
                    embeddingDimensions: E,
                    hiddenSize: H,
                    tokens: model.tokens.slice(),
                    embeddings: model.embeddings.map(row => row.slice()),

                    updateInputWeights: zeroMatrix(H, E),
                    updateRecurrentWeights: zeroMatrix(H, H),
                    updateBiases: new Array(H).fill(-5),

                    resetInputWeights: zeroMatrix(H, E),
                    resetRecurrentWeights: zeroMatrix(H, H),
                    resetBiases: new Array(H).fill(5),

                    candidateInputWeights: model.inputWeights.map(row => row.slice()),
                    candidateRecurrentWeights: model.recurrentWeights.map(row => row.slice()),
                    candidateBiases: model.hiddenBiases.slice(),

                    outputWeights: model.outputWeights.map(row => row.slice()),
                    outputBiases: model.outputBiases.slice()
                };
            } else {
                this.validateSequenceModel(model);
                baseModel = JSON.parse(JSON.stringify(model));
            }

            const oldVocabularySize = baseModel.vocabularySize;
            const newVocabularySize = vocabulary.tokens.length;
            const H = baseModel.hiddenSize;
            const E = baseModel.embeddingDimensions;

            if (newVocabularySize < oldVocabularySize) {
                throw new Error("The new vocabulary cannot be shorter than the existing model vocabulary.");
            }

            for (let i = 0; i < oldVocabularySize; i++) {
                if (vocabulary.tokens[i] !== baseModel.tokens[i]) {
                    throw new Error("Vocabulary order changed. Existing model token IDs must not be rearranged.");
                }
            }

            if (embeddingTable.vocabularySize !== newVocabularySize) {
                throw new Error("Vocabulary and embedding table sizes do not match.");
            }

            for (let i = 0; i < newVocabularySize; i++) {
                if (embeddingTable.tokens[i] !== vocabulary.tokens[i]) {
                    throw new Error("Vocabulary and embedding token order do not match.");
                }
            }

            if (embeddingTable.dimensions !== E) {
                throw new Error("Embedding dimensions cannot change while updating an existing model.");
            }

            if (newVocabularySize * H + 3 * H * H + 3 * H * E > 2000000) {
                throw new Error("Updated GRU model is too large for this browser project.");
            }

            // Keep learned vectors for existing IDs; take only newly appended
            // token vectors from the external embedding table.
            const synchronizedEmbeddings = new Array(newVocabularySize);
            for (let i = 0; i < newVocabularySize; i++) {
                synchronizedEmbeddings[i] = i < oldVocabularySize
                    ? baseModel.embeddings[i].slice()
                    : embeddingTable.values[i].slice();
            }
            synchronizedEmbeddings[0] = new Array(E).fill(0);

            const outputWeights = baseModel.outputWeights.map(row => row.slice());
            const outputBiases = baseModel.outputBiases.slice();
            const addedTokens = newVocabularySize - oldVocabularySize;

            if (addedTokens > 0) {
                // Skip the seeded draws for the six GRU matrices so appended
                // output rows are stable and repeatable across vocabulary batches.
                const random = this.seededRandom(seed);
                const valuesToSkip = 3 * H * E + 3 * H * H + oldVocabularySize * H;
                for (let i = 0; i < valuesToSkip; i++) random();

                const outputLimit = Math.sqrt(1 / H);
                for (let token = 0; token < addedTokens; token++) {
                    const row = new Array(H);
                    for (let h = 0; h < H; h++) {
                        row[h] = (random() * 2 - 1) * outputLimit;
                    }
                    outputWeights.push(row);
                    outputBiases.push(0);
                }
            }

            const updatedModel = {
                ...baseModel,
                type: "myai-gru-v1",
                modelVersion: 2,
                cellType: "GRU",
                vocabularySize: newVocabularySize,
                tokens: vocabulary.tokens.slice(),
                embeddings: synchronizedEmbeddings,
                outputWeights,
                outputBiases
            };

            // New words: keep the optimizer momentum instead of silently
            // losing it (its arrays are tied to the vocabulary size).
            let optimizerNote = null;
            if (addedTokens > 0 && baseModel.optimizer) {
                const grownAdam = this.growAdamForVocabulary(
                    baseModel.optimizer, oldVocabularySize, newVocabularySize, E, H
                );

                if (grownAdam) {
                    updatedModel.optimizer = grownAdam;
                    optimizerNote = "Adam state kept and extended for " + addedTokens + " new token(s)";
                } else {
                    delete updatedModel.optimizer;
                    optimizerNote = "saved Adam state did not match the model, so it was dropped";
                }
            }

            this.validateSequenceModel(updatedModel);

            if (optimizerNote) console.log("GEF vocabulary updated:", optimizerNote + ".");

            if (wasLegacyRNN) {
                console.log("GEF model upgraded: vanilla RNN → GRU.");
                console.log("Existing embeddings, output weights, and output biases were retained.");
                console.log("RNN candidate weights were reused; GRU gates were initialized to approximate the old RNN.");
            }

            return updatedModel;
        }



        // Grows saved Adam state when new words are appended to the
        // vocabulary: embeddings, output weights and output biases gain rows
        // for the new tokens. Old entries are kept untouched; new entries
        // start with no momentum and the mean second moment of their group,
        // the same rule growHiddenSize() uses. Returns null when the saved
        // state does not match the old model (it is then dropped).
        growAdamForVocabulary(saved, oldV, newV, E, H) {
            if (!saved || saved.type !== "adam" || !Number.isInteger(saved.step) || saved.step < 0 ||
                !saved.m || !saved.v) return null;

            const oldSizes = {emb: oldV * E, oW: oldV * H, oB: oldV};
            const newSizes = {emb: newV * E, oW: newV * H, oB: newV};
            const m = {}, v = {};

            for (const name of this.adamParameterNames) {
                const oldM = saved.m[name], oldVv = saved.v[name];
                const expected = oldSizes[name] !== undefined ? oldSizes[name] : null;

                if (!Array.isArray(oldM) || !Array.isArray(oldVv) || oldM.length !== oldVv.length ||
                    (expected !== null && oldM.length !== expected)) return null;

                if (expected === null) {
                    // GRU matrices do not depend on the vocabulary.
                    m[name] = oldM.slice();
                    v[name] = oldVv.slice();
                    continue;
                }

                let mean = 0;
                for (let i = 0; i < oldVv.length; i++) mean += oldVv[i];
                mean = oldVv.length ? mean / oldVv.length : 0;

                m[name] = oldM.concat(new Array(newSizes[name] - oldM.length).fill(0));
                v[name] = oldVv.concat(new Array(newSizes[name] - oldVv.length).fill(mean));
            }

            return {
                type: "adam", step: saved.step,
                beta1: saved.beta1, beta2: saved.beta2, epsilon: saved.epsilon,
                m, v
            };
        }

        // --------------------------------------------------
        // Growing the hidden size
        // --------------------------------------------------
        // Returns a NEW model with a larger GRU hidden layer that behaves
        // exactly like the old one until it is trained further.
        //
        // How it keeps everything GEF already learned:
        //   * every old weight is copied unchanged;
        //   * the new hidden units get random input/recurrent weights (so
        //     they can learn different things from each other), zero bias;
        //   * the connections that would let a new unit influence anything
        //     (old units' recurrent weights from it, and the output weights
        //     from it) start at exactly 0, so the old outputs are unchanged.
        // Training then gradually wires the new units in. Saved Adam state is
        // grown too: old entries are kept, new entries start with no momentum
        // and a typical second-moment size (the mean of that group's old
        // values), so the first updates of the new weights are not oversized.
        growHiddenSize(model, newHiddenSize, seed) {
            this.validateSequenceModel(model);

            if (!Number.isInteger(newHiddenSize) || newHiddenSize < 1 || newHiddenSize > 256) {
                throw new Error("New hidden size must be a whole number from 1 to 256.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const V = model.vocabularySize, E = model.embeddingDimensions;
            const H = model.hiddenSize, N = newHiddenSize;

            if (N <= H) {
                throw new Error("Hidden size can only grow. The model already has " + H +
                    " hidden units; choose a number above " + H + ".");
            }

            if (V * N + 3 * N * N + 3 * N * E > 2000000) {
                throw new Error("GRU model would be too large for this browser project at hidden size " + N + ".");
            }

            const random = this.seededRandom(seed);
            const inputLimit = Math.sqrt(1 / E);
            const recurrentLimit = Math.sqrt(1 / N);
            const extra = N - H;

            const randomRow = (length, limit) => {
                const row = new Array(length);
                for (let i = 0; i < length; i++) row[i] = (random() * 2 - 1) * limit;
                return row;
            };

            // H x E  ->  N x E : old rows kept, new rows random.
            const growInput = old => {
                const out = old.map(row => row.slice());
                for (let r = 0; r < extra; r++) out.push(randomRow(E, inputLimit));
                return out;
            };

            // H x H  ->  N x N : old rows get zeros for the new columns
            // (old units ignore new units), new rows are random.
            const growRecurrent = old => {
                const out = old.map(row => row.concat(new Array(extra).fill(0)));
                for (let r = 0; r < extra; r++) out.push(randomRow(N, recurrentLimit));
                return out;
            };

            const growBias = old => old.concat(new Array(extra).fill(0));

            const grown = {
                ...model,
                hiddenSize: N,
                embeddings: model.embeddings.map(row => row.slice()),
                tokens: model.tokens.slice(),
                identity: model.identity && typeof model.identity === "object"
                    ? JSON.parse(JSON.stringify(model.identity)) : model.identity,

                updateInputWeights: growInput(model.updateInputWeights),
                updateRecurrentWeights: growRecurrent(model.updateRecurrentWeights),
                updateBiases: growBias(model.updateBiases),

                resetInputWeights: growInput(model.resetInputWeights),
                resetRecurrentWeights: growRecurrent(model.resetRecurrentWeights),
                resetBiases: growBias(model.resetBiases),

                candidateInputWeights: growInput(model.candidateInputWeights),
                candidateRecurrentWeights: growRecurrent(model.candidateRecurrentWeights),
                candidateBiases: growBias(model.candidateBiases),

                // V x H -> V x N : new columns are 0, so outputs are unchanged.
                outputWeights: model.outputWeights.map(row => row.concat(new Array(extra).fill(0))),
                outputBiases: model.outputBiases.slice()
            };

            delete grown.optimizer;
            let optimizerNote = "no saved Adam state";

            const saved = model.optimizer;
            if (saved && saved.type === "adam" && Number.isInteger(saved.step) && saved.step >= 0 &&
                saved.m && saved.v) {
                const oldSizes = {
                    emb: V * E, uW: H * E, uR: H * H, uB: H, rW: H * E, rR: H * H, rB: H,
                    cW: H * E, cR: H * H, cB: H, oW: V * H, oB: V
                };
                // Where each old entry lives in the new, larger array.
                const mapIndex = {
                    uW: i => i, rW: i => i, cW: i => i,
                    uB: i => i, rB: i => i, cB: i => i,
                    emb: i => i, oB: i => i,
                    uR: i => Math.floor(i / H) * N + (i % H),
                    rR: i => Math.floor(i / H) * N + (i % H),
                    cR: i => Math.floor(i / H) * N + (i % H),
                    oW: i => Math.floor(i / H) * N + (i % H)
                };
                const newSizes = {
                    emb: V * E, uW: N * E, uR: N * N, uB: N, rW: N * E, rR: N * N, rB: N,
                    cW: N * E, cR: N * N, cB: N, oW: V * N, oB: V
                };

                let usable = true;
                for (const name of this.adamParameterNames) {
                    const m = saved.m[name], v = saved.v[name];
                    if (!Array.isArray(m) || !Array.isArray(v) ||
                        m.length !== oldSizes[name] || v.length !== oldSizes[name]) {
                        usable = false;
                        break;
                    }
                }

                if (usable) {
                    const m = {}, v = {};

                    for (const name of this.adamParameterNames) {
                        const oldM = saved.m[name], oldV = saved.v[name];
                        let meanV = 0;
                        for (let i = 0; i < oldV.length; i++) meanV += oldV[i];
                        meanV = oldV.length ? meanV / oldV.length : 0;

                        const newM = new Array(newSizes[name]).fill(0);
                        const newV = new Array(newSizes[name]).fill(meanV);

                        for (let i = 0; i < oldM.length; i++) {
                            const target = mapIndex[name](i);
                            newM[target] = oldM[i];
                            newV[target] = oldV[i];
                        }

                        m[name] = newM;
                        v[name] = newV;
                    }

                    grown.optimizer = {
                        type: "adam", step: saved.step,
                        beta1: saved.beta1, beta2: saved.beta2, epsilon: saved.epsilon,
                        m, v
                    };
                    optimizerNote = "Adam state kept and grown (step " + saved.step + ")";
                } else {
                    optimizerNote = "saved Adam state did not match the model, so it was dropped";
                }
            }

            this.validateSequenceModel(grown);

            console.log("GEF hidden size grown:", H, "->", N,
                "| parameters:", this.countParameters(model), "->", this.countParameters(grown),
                "|", optimizerNote);
            console.log("Existing behaviour is unchanged until training continues.");

            return grown;
        }

        countParameters(model) {
            const V = model.vocabularySize, E = model.embeddingDimensions, H = model.hiddenSize;
            return V * E + 3 * H * E + 3 * H * H + 3 * H + V * H + V;
        }

        // Converts output scores into probabilities.
        // PAD and BOS are blocked because they should not be generated as words.
        softmaxLanguage(logits) {
            if (!Array.isArray(logits) && !ArrayBuffer.isView(logits)) {
                throw new Error("The model needs at least four vocabulary tokens.");
            }

            if (logits.length < 4) {
                throw new Error("The model needs at least four vocabulary tokens.");
            }

            const probabilities = new Array(logits.length);
            this.softmaxFlat(logits, probabilities, logits.length);
            return probabilities;
        }

        // Verifies the vocabulary matches the model (cached per pair).
        checkVocabularyMatchesModel(vocabulary, model, message) {
            if (this._vocabMatches.get(vocabulary) === model) return;

            if (vocabulary.tokens.length !== model.vocabularySize ||
                vocabulary.tokens.some((token, index) => token !== model.tokens[index])) {
                throw new Error(message);
            }

            this._vocabMatches.set(vocabulary, model);
        }

        // Converts a training dataset into prepared examples:
        //   {tokens, responseStart, targetMask, targetCount}
        // - tokens        token IDs (BOS ... EOS)
        // - responseStart index of the first assistant-response token
        //                 (the first token after "gef :")
        // - targetMask    targetMask[t] = 1 when predicting tokens[t + 1] from
        //                 position t is trained/evaluated (assistant tokens + EOS).
        //                 Prompt tokens are context only: they still go through
        //                 the GRU forward and backward pass, but get no output loss.
        // - targetCount   number of 1s in targetMask
        //
        // Each item may be {text:"user: hi. gef: hello!"}, {tokens:[...]},
        // a raw ID array (all three auto-detect the "gef :" marker), or
        // {prompt:"user: hi. gef:", response:"hello!"}. An explicit numeric
        // `responseStart` on a {tokens}/{text} item overrides auto-detection.
        // Multi-turn text trains every "gef :" turn, up to the next "user :".
        // --------------------------------------------------
        // Engine 10: dataset preprocessing cache
        // --------------------------------------------------

        // Two 32-bit hashes (FNV-1a and a multiplicative mix) over everything that
        // can change the prepared sequences. Much cheaper than tokenizing, and
        // 64 bits plus the length make an accidental collision negligible.
        datasetFingerprint(dataset) {
            let h1 = 0x811c9dc5 | 0, h2 = 0x2545f491 | 0;
            const mix = c => {
                h1 = Math.imul(h1 ^ c, 16777619);
                h2 = Math.imul(h2 ^ (c + 0x9e3779b9), 0x85ebca6b);
                h2 ^= h2 >>> 13;
            };
            const str = s => { for (let i = 0; i < s.length; i++) mix(s.charCodeAt(i)); mix(0x10001); };
            const ids = a => { for (let i = 0; i < a.length; i++) mix(a[i] | 0); mix(0x10002); };
            for (let i = 0; i < dataset.length; i++) {
                const s = dataset[i];
                if (Array.isArray(s)) { mix(1); ids(s); continue; }
                if (!s || typeof s !== "object") { mix(9); continue; }
                mix(2);
                if (typeof s.prompt === "string") { mix(3); str(s.prompt); }
                if (typeof s.response === "string") { mix(4); str(s.response); }
                if (Array.isArray(s.tokens)) { mix(5); ids(s.tokens); }
                if (typeof s.text === "string") { mix(6); str(s.text); }
                if (s.responseStart !== undefined) { mix(7); mix(Number(s.responseStart) | 0); }
            }
            return dataset.length + ":" + (h1 >>> 0).toString(36) + ":" + (h2 >>> 0).toString(36);
        }

        vocabularyFingerprint(vocabulary) {
            let fp = this._vocabFingerprints.get(vocabulary);
            if (fp && fp.n === vocabulary.tokens.length) return fp.key;
            let h1 = 0x811c9dc5 | 0, h2 = 0x2545f491 | 0;
            for (const token of vocabulary.tokens) {
                for (let i = 0; i < token.length; i++) {
                    const c = token.charCodeAt(i);
                    h1 = Math.imul(h1 ^ c, 16777619);
                    h2 = Math.imul(h2 ^ (c + 0x9e3779b9), 0x85ebca6b);
                    h2 ^= h2 >>> 13;
                }
                h1 = Math.imul(h1 ^ 0x10001, 16777619);
            }
            const key = vocabulary.tokens.length + ":" + (h1 >>> 0).toString(36) + ":" + (h2 >>> 0).toString(36);
            this._vocabFingerprints.set(vocabulary, {n: vocabulary.tokens.length, key});
            return key;
        }

        clearDatasetCache() {
            this._datasetCache.clear();
            this._datasetCacheStats.entries = 0;
            this._datasetCacheStats.tokens = 0;
        }

        // Returns the prepared sequences for (dataset, vocabulary, speaker). The
        // result is shared between calls and must be treated as read-only (training,
        // evaluation and the GPU packing only ever read it).
        prepareSequenceDataset(dataset, vocabulary, model) {
            const defaults = this.trainingDefaults || {};
            const stats = this._datasetCacheStats;
            if (defaults.datasetCache === false || !Array.isArray(dataset) || dataset.length === 0 ||
                !vocabulary || !model) {
                const t0 = now();
                const out = this._prepareSequenceDatasetUncached(dataset, vocabulary, model);
                this._lastDatasetPrep = {cache: "off", hit: false, ms: now() - t0, examples: out.length};
                return out;
            }

            const t0 = now();
            // Same checks as the uncached path, so a cache hit can never accept a
            // vocabulary the model does not match.
            this.validateVocabulary(vocabulary);
            if (vocabulary.tokens.length !== model.vocabularySize) {
                throw new Error("The training vocabulary size does not match the model. Update the model first.");
            }
            for (let i = 0; i < vocabulary.tokens.length; i++) {
                if (vocabulary.tokens[i] !== model.tokens[i]) {
                    throw new Error("Training vocabulary order does not match the model token IDs.");
                }
            }

            const speaker = (model.identity && typeof model.identity.name === "string") ? model.identity.name : "";
            const key = this.datasetFingerprint(dataset) + "|" + this.vocabularyFingerprint(vocabulary) + "|" + speaker;
            const hit = this._datasetCache.get(key);
            if (hit) {
                this._datasetCache.delete(key);        // refresh LRU position
                this._datasetCache.set(key, hit);
                stats.hits++;
                this._lastDatasetPrep = {cache: "on", hit: true, ms: now() - t0, examples: hit.sequences.length};
                return hit.sequences;
            }

            const sequences = this._prepareSequenceDatasetUncached(dataset, vocabulary, model);
            let tokens = 0;
            for (const s of sequences) tokens += s.tokens.length;
            stats.misses++;
            this._datasetCache.set(key, {sequences, tokens});
            // Keep at most 6 datasets and about 4 million tokens.
            let total = 0;
            for (const e of this._datasetCache.values()) total += e.tokens;
            while (this._datasetCache.size > 6 || (total > 4e6 && this._datasetCache.size > 1)) {
                const oldest = this._datasetCache.keys().next().value;
                total -= this._datasetCache.get(oldest).tokens;
                this._datasetCache.delete(oldest);
            }
            stats.entries = this._datasetCache.size;
            stats.tokens = total;
            this._lastDatasetPrep = {cache: "on", hit: false, ms: now() - t0, examples: sequences.length};
            return sequences;
        }

        // --------------------------------------------------
        // Engine 10: batch layouts
        // --------------------------------------------------

        // Decides which sequences form each mini-batch and in which order they come.
        //   "random" (default): a fresh shuffle every epoch, exactly Engine 9 (same
        //     random numbers, same batches).
        //   "length-bucketed": sequences of similar length share a batch, built once
        //     (batches keep the same members every epoch; their ORDER is shuffled each
        //     epoch, the shortest leftover batch comes last). Less padding and fewer
        //     chunks, and the packed GPU upload arrays can be reused across epochs.
        //     It changes which sequences are averaged together, so compare validation
        //     loss before adopting it.
        //   "length-pooled": every epoch the shuffled sequences are cut into pools of
        //     poolFactor batches; inside a pool they are sorted by length and cut into
        //     batches, then ALL batches are shuffled. Batches hold similar lengths
        //     (little padding) but their members change every epoch, so the grouping
        //     bias of "length-bucketed" is much smaller. It still changes which
        //     sequences share an update: compare validation loss before adopting it.
        createBatchLayout(kind, sequences, batchSize, random, poolFactor) {
            const N = sequences.length;
            const all = () => sequences.map((_, index) => index);
            if (kind === "length-pooled" && batchSize >= 2 && N > batchSize) {
                const pool = Math.max(1, Math.floor(poolFactor || 16)) * batchSize;
                let current = [];
                return {
                    kind: "length-pooled", preps: new Map(), prepBytes: 0,
                    nextOrder: () => {
                        const idx = this.shuffleArray(all(), random);
                        const full = [], partial = [];
                        for (let p = 0; p < N; p += pool) {
                            const slice = idx.slice(p, p + pool);
                            slice.sort((a, c) => sequences[c].tokens.length - sequences[a].tokens.length);   // stable
                            for (let b = 0; b < slice.length; b += batchSize) {
                                const batch = slice.slice(b, b + batchSize);
                                (batch.length === batchSize ? full : partial).push(batch);
                            }
                        }
                        this.shuffleArray(full, random);
                        current = full.concat(partial);                  // the short batch stays last
                        const order = [];
                        for (const batch of current) for (const j of batch) order.push(j);
                        return order;
                    },
                    idOf: () => null,
                    groupAt: bi => current[bi].map(j => sequences[j])
                };
            }
            if (kind !== "length-bucketed" || batchSize < 2 || N <= batchSize) {
                return {
                    kind: "random", preps: new Map(), prepBytes: 0,
                    nextOrder: () => this.shuffleArray(all(), random),
                    idOf: () => null,
                    groupAt: (bi, order) => {
                        const group = [];
                        for (let k = bi * batchSize; k < Math.min(order.length, (bi + 1) * batchSize); k++) group.push(sequences[order[k]]);
                        return group;
                    }
                };
            }
            const full = Math.floor(N / batchSize);
            let batches = null, groups = null, epochIds = null;
            const build = () => {
                const idx = this.shuffleArray(all(), random);        // random tie-breaking
                idx.sort((a, c) => sequences[c].tokens.length - sequences[a].tokens.length);   // stable
                batches = []; groups = [];
                for (let i = 0; i < full; i++) batches.push(idx.slice(i * batchSize, (i + 1) * batchSize));
                if (full * batchSize < N) batches.push(idx.slice(full * batchSize));
                for (const b of batches) groups.push(b.map(j => sequences[j]));
            };
            return {
                kind: "length-bucketed", preps: new Map(), prepBytes: 0,
                nextOrder: () => {
                    if (!batches) build();
                    const ids = this.shuffleArray(Array.from({length: full}, (_, i) => i), random);
                    if (batches.length > full) ids.push(full);
                    epochIds = ids;
                    const order = [];
                    for (const id of ids) for (const j of batches[id]) order.push(j);
                    return order;
                },
                idOf: bi => epochIds[bi],
                groupAt: bi => groups[epochIds[bi]]
            };
        }

        _prepareSequenceDatasetUncached(dataset, vocabulary, model) {
            this.validateVocabulary(vocabulary);

            if (!Array.isArray(dataset) || dataset.length === 0) {
                throw new Error("Dataset must be a non-empty array of training examples.");
            }

            if (vocabulary.tokens.length !== model.vocabularySize) {
                throw new Error("The training vocabulary size does not match the model. Update the model first.");
            }

            for (let i = 0; i < vocabulary.tokens.length; i++) {
                if (vocabulary.tokens[i] !== model.tokens[i]) {
                    throw new Error("Training vocabulary order does not match the model token IDs.");
                }
            }

            const sequences = new Array(dataset.length);

            // Speaker markers. The assistant's name comes from the model identity.
            const speakerName = (model.identity && typeof model.identity.name === "string")
                ? (this.tokenize(model.identity.name)[0] || "gef")
                : "gef";
            const idMap = this.vocabularyMap(vocabulary);
            const assistantID = idMap.has(speakerName) ? idMap.get(speakerName) : -1;
            const userID = idMap.has("user") ? idMap.get("user") : -1;
            const colonID = idMap.has(":") ? idMap.get(":") : -1;

            for (let sampleIndex = 0; sampleIndex < dataset.length; sampleIndex++) {
                const sample = dataset[sampleIndex];
                let tokenIDs;
                let explicitStart = null;

                if (Array.isArray(sample)) {
                    tokenIDs = sample.slice();
                } else if (sample && typeof sample === "object") {
                    if (typeof sample.prompt === "string" && typeof sample.response === "string") {
                        const promptIDs = this.encodeTextToIDs(sample.prompt, vocabulary);
                        promptIDs.pop(); // drop prompt EOS
                        const responseIDs = this.encodeTextToIDs(sample.response, vocabulary);
                        responseIDs.shift(); // drop response BOS (keeps final EOS)
                        tokenIDs = promptIDs.concat(responseIDs);
                        explicitStart = promptIDs.length;
                    } else if (Array.isArray(sample.tokens)) {
                        tokenIDs = sample.tokens.slice();
                    } else if (typeof sample.text === "string") {
                        tokenIDs = this.encodeTextToIDs(sample.text, vocabulary);
                    } else {
                        throw new Error("Dataset example " + sampleIndex + " needs a tokens array or text string.");
                    }

                    if (explicitStart === null && sample.responseStart !== undefined) {
                        if (!Number.isInteger(sample.responseStart) || sample.responseStart < 1) {
                            throw new Error("Dataset example " + sampleIndex + " has an invalid responseStart.");
                        }
                        explicitStart = sample.responseStart;
                    }
                } else {
                    throw new Error("Dataset example " + sampleIndex + " is invalid.");
                }

                if (tokenIDs.length < 2) {
                    throw new Error("Dataset example " + sampleIndex + " needs at least two tokens.");
                }

                if (tokenIDs.length > 512) {
                    throw new Error("Dataset example " + sampleIndex + " is longer than the 512-token limit.");
                }

                for (let i = 0; i < tokenIDs.length; i++) {
                    const id = tokenIDs[i];

                    if (!Number.isInteger(id) || id < 0 || id >= model.vocabularySize) {
                        throw new Error("Dataset example " + sampleIndex + " contains an invalid token ID at position " + i + ".");
                    }

                    // PAD and BOS are masked by the language-model softmax, so they
                    // cannot be used as targets. Normal encoded text starts with BOS
                    // and ends with EOS, which is supported.
                    if (i > 0 && (id === 0 || id === 2)) {
                        throw new Error("PAD and BOS cannot be target tokens. Do not pad training sequences; encode each text separately.");
                    }
                }

                // Build the assistant-only target mask.
                // Target index p (the token being predicted) is trained when
                // it is inside an assistant response; position t = p - 1.
                const T = tokenIDs.length - 1;
                const targetMask = new Uint8Array(T);
                let responseStart = -1;

                if (explicitStart !== null) {
                    if (explicitStart >= tokenIDs.length) {
                        throw new Error("Dataset example " + sampleIndex + ": responseStart is past the end of the example.");
                    }
                    responseStart = explicitStart;
                    for (let p = explicitStart; p <= T; p++) targetMask[p - 1] = 1;
                } else {
                    let inResponse = false;

                    for (let p = 1; p <= T; p++) {
                        // A speaker marker is "name" followed by ":". The marker
                        // tokens themselves are prompt/context, not targets.
                        if (p + 1 <= T &&
                            tokenIDs[p + 1] === colonID && colonID !== -1) {
                            if (tokenIDs[p] === assistantID && assistantID !== -1) {
                                inResponse = true;
                                p += 1; // skip the colon
                                if (responseStart === -1) responseStart = p + 1;
                                continue;
                            }
                            if (tokenIDs[p] === userID && userID !== -1) {
                                inResponse = false;
                                p += 1;
                                continue;
                            }
                        }

                        if (inResponse) targetMask[p - 1] = 1;
                    }
                }

                let targetCount = 0;
                for (let t = 0; t < T; t++) targetCount += targetMask[t];

                if (responseStart === -1 || targetCount === 0) {
                    throw new Error(
                        "Dataset example " + sampleIndex + " has no assistant response to train on. " +
                        "Use the form \"user: ... " + speakerName + ": ...\", or give a " +
                        "{prompt, response} pair or an explicit responseStart."
                    );
                }

                sequences[sampleIndex] = {
                    tokens: tokenIDs,
                    responseStart,
                    targetMask,
                    targetCount
                };
            }

            return sequences;
        }

        // Cross-entropy for one sequence using flat parameters (no changes made).
        // `mask` (optional) restricts the loss to assistant targets.
        evaluateSequenceFlat(f, tokenIDs, ws, logits, mask) {
            return this.runGeneratorSync(this.evaluateSequenceGen(f, tokenIDs, ws, logits, null, mask));
        }

        // Runs a resumable job to completion without yielding.
        runGeneratorSync(generator) {
            let step = generator.next();
            while (!step.done) step = generator.next();
            return step.value;
        }

        // Runs a resumable job, giving the browser a turn whenever it asks.
        async runGenerator(generator, clock) {
            let step = generator.next();
            while (!step.done) {
                const waitStart = now();
                await this.yieldToBrowser();
                clock.last = now();
                clock.yielded += clock.last - waitStart;
                step = generator.next();
            }
            return step.value;
        }

        // Resumable evaluation: yields (a signal, not a value) once ~20 ms of
        // work has built up, so even a 512-token sequence cannot block the page.
        // With a `mask`, only masked targets count toward the loss, which is
        // averaged over the masked tokens. The GRU still runs over every token.
        *evaluateSequenceGen(f, tokenIDs, ws, logits, clock, mask) {
            const T = tokenIDs.length - 1;
            const H = f.H, V = f.V;
            let count = T;
            let totalLoss = 0;

            if (mask) {
                count = 0;
                for (let t = 0; t < T; t++) count += mask[t];
                if (count === 0) return 0;
            }

            for (let t = 0; t < T; t++) {
                if (clock && now() - clock.last >= 20) yield;
                this.gruStepFlat(
                    f, tokenIDs[t],
                    t === 0 ? ws.zero : ws.Hs,
                    t === 0 ? 0 : (t - 1) * H,
                    ws, t
                );
            }

            // Scores for 4 assistant positions at a time (same numbers as
            // scoring them one by one, with far fewer weight reloads).
            const buf = this.blockBufferFor(logits, V);
            const targets = this.collectTargets(T, mask, count);
            let g = 0;

            for (; g + 4 <= count; g += 4) {
                if (clock && now() - clock.last >= 20) yield;
                const t0 = targets[g], t1 = targets[g + 1], t2 = targets[g + 2], t3 = targets[g + 3];
                this.scoresBlock4(f, ws.Hs, t0 * H, t1 * H, t2 * H, t3 * H, buf);
                totalLoss += this.crossEntropyAt(buf, 0, V, tokenIDs[t0 + 1]);
                totalLoss += this.crossEntropyAt(buf, V, V, tokenIDs[t1 + 1]);
                totalLoss += this.crossEntropyAt(buf, 2 * V, V, tokenIDs[t2 + 1]);
                totalLoss += this.crossEntropyAt(buf, 3 * V, V, tokenIDs[t3 + 1]);
            }

            for (; g < count; g++) {
                const t = targets[g];
                this.logitsFlat(f, ws.Hs, t * H, buf);
                totalLoss += this.crossEntropyAt(buf, 0, V, tokenIDs[t + 1]);
            }

            return totalLoss / count;
        }

        // Calculates cross-entropy for one sequence without changing the model.
        evaluateSequenceExample(tokenIDs, model) {
            const f = this.getFlat(model);
            const ws = this.createStepBuffers(f.H, tokenIDs.length - 1);
            return this.evaluateSequenceFlat(f, tokenIDs, ws, new Float64Array(f.V));
        }

        // Gradient buffers + scratch space for flat BPTT training.
        // `options`: {optimizer: "adam" | "sgd", maxGradNorm, adamState}
        createTrainingState(f, maxSteps, options) {
            const V = f.V, E = f.E, H = f.H;
            const opts = options || {};
            const optimizer = opts.optimizer === "sgd" ? "sgd" : "adam";

            return {
                optimizer,
                maxGradNorm: Number.isFinite(opts.maxGradNorm) && opts.maxGradNorm > 0 ? opts.maxGradNorm : 1,
                adam: optimizer === "adam" ? (opts.adamState || this.createAdamState(f)) : null,
                ws: this.createStepBuffers(H, maxSteps),
                logits: new Float64Array(V),
                probs: new Float64Array(V),

                // Output-layer gradient on each hidden state, the gate
                // gradients of every step (for deferred weight gradients;
                // the extra last slot stays zero), and index scratch.
                dhOut: new Float64Array(maxSteps * H),
                GU: new Float64Array((maxSteps + 1) * H),
                GR: new Float64Array((maxSteps + 1) * H),
                GC: new Float64Array((maxSteps + 1) * H),
                zeroSlot: maxSteps * H,
                outPos: new Int32Array(maxSteps),
                inputSteps: new Int32Array(maxSteps),

                // Mini-batching: gradients keep accumulating while deferUpdate
                // is true; flushBatch() applies one optimizer step.
                deferUpdate: false,
                pendingTargets: 0,

                // GPU mini-batch training: output-layer state on the GPU and one
                // forward workspace per sequence of the batch.
                maxSteps,
                gpuOut: null,
                batchWs: [],

                // Sampled softmax: output rows that received gradient.
                outTouched: new Uint8Array(V),
                outTouchedList: [],
                sampled: opts.sampled ? this.createSampledState(f, maxSteps, opts.sampled) : null,
                prof: opts.profile ? {
                    forward: 0, output: 0, backward: 0, weightGrad: 0, optimizer: 0, gpuFused: 0,
                    sequences: 0, positions: 0, targets: 0
                } : null,

                gUW: new Float64Array(H * E), gUR: new Float64Array(H * H), gUB: new Float64Array(H),
                gRW: new Float64Array(H * E), gRR: new Float64Array(H * H), gRB: new Float64Array(H),
                gCW: new Float64Array(H * E), gCR: new Float64Array(H * H), gCB: new Float64Array(H),
                gO: new Float64Array(V * H), gOB: new Float64Array(V),
                gEmb: new Float64Array(V * E),
                touched: new Uint8Array(V),
                touchedList: [],

                hg: new Float64Array(H),
                fut: new Float64Array(H),
                prevG: new Float64Array(H),
                upre: new Float64Array(H),
                rpre: new Float64Array(H),
                cpre: new Float64Array(H),
                crg: new Float64Array(H),
                eg: new Float64Array(E)
            };
        }

        // --------------------------------------------------
        // Adam optimizer
        // --------------------------------------------------

        get adamParameterNames() {
            return ["emb", "uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB", "oW", "oB"];
        }

        // Fresh Adam state: first moment m, second moment v, step counter.
        createAdamState(f) {
            const m = {}, v = {};
            for (const name of this.adamParameterNames) {
                m[name] = new Float64Array(f[name].length);
                v[name] = new Float64Array(f[name].length);
            }
            return {step: 0, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, m, v};
        }

        // Plain-JSON form, stored on the model so training can resume with
        // its accumulated momentum.
        serializeAdamState(state) {
            const m = {}, v = {};
            for (const name of this.adamParameterNames) {
                m[name] = Array.from(state.m[name]);
                v[name] = Array.from(state.v[name]);
            }
            return {
                type: "adam", step: state.step,
                beta1: state.beta1, beta2: state.beta2, epsilon: state.epsilon,
                m, v
            };
        }

        // Returns a usable Adam state for `f` from saved data, or null when
        // there is none or its shapes no longer match (e.g. vocabulary grew).
        restoreAdamState(saved, f) {
            if (!saved || saved.type !== "adam" || !Number.isInteger(saved.step) || saved.step < 0 ||
                !saved.m || !saved.v) return null;

            const state = this.createAdamState(f);
            state.step = saved.step;
            if (Number.isFinite(saved.beta1)) state.beta1 = saved.beta1;
            if (Number.isFinite(saved.beta2)) state.beta2 = saved.beta2;
            if (Number.isFinite(saved.epsilon)) state.epsilon = saved.epsilon;

            for (const name of this.adamParameterNames) {
                const m = saved.m[name], v = saved.v[name];
                if (!Array.isArray(m) || !Array.isArray(v) ||
                    m.length !== f[name].length || v.length !== f[name].length) return null;
                for (let i = 0; i < m.length; i++) {
                    if (!Number.isFinite(m[i]) || !Number.isFinite(v[i]) || v[i] < 0) return null;
                    state.m[name][i] = m[i];
                    state.v[name][i] = v[i];
                }
            }

            return state;
        }

        // One Adam step on the gradients the sequence just produced.
        // Gradients are the sum over assistant targets; `scale` (1/targets)
        // turns them into the mean-loss gradient. The whole gradient is
        // clipped by its global L2 norm, then every parameter takes an
        // Adam update. Gradient buffers are cleared as they are consumed.
        // Embeddings are updated lazily: only rows seen in this sequence
        // move (sparse Adam); other rows keep their moments untouched.
        applyAdamStep(f, s, learningRate, scale) {
            const adam = s.adam;
            const dense = [
                [f.uW, s.gUW, adam.m.uW, adam.v.uW], [f.uR, s.gUR, adam.m.uR, adam.v.uR],
                [f.uB, s.gUB, adam.m.uB, adam.v.uB],
                [f.rW, s.gRW, adam.m.rW, adam.v.rW], [f.rR, s.gRR, adam.m.rR, adam.v.rR],
                [f.rB, s.gRB, adam.m.rB, adam.v.rB],
                [f.cW, s.gCW, adam.m.cW, adam.v.cW], [f.cR, s.gCR, adam.m.cR, adam.v.cR],
                [f.cB, s.gCB, adam.m.cB, adam.v.cB],
                [f.oW, s.gO, adam.m.oW, adam.v.oW], [f.oB, s.gOB, adam.m.oB, adam.v.oB]
            ];
            const E = f.E, H = f.H;
            // With sampled softmax the last two entries (output weights and
            // biases) are updated sparsely below instead of densely here.
            const gpuOut = s.gpuOut || null;
            const denseCount = (s.sampled || gpuOut) ? dense.length - 2 : dense.length;

            let sumSquares = 0;
            for (let k = 0; k < denseCount; k++) {
                const g = dense[k][1];
                const n = g.length;
                for (let i = 0; i < n; i++) sumSquares += g[i] * g[i];
            }
            for (let k = 0; k < s.touchedList.length; k++) {
                const o = s.touchedList[k] * E;
                for (let e = 0; e < E; e++) {
                    const g = s.gEmb[o + e];
                    sumSquares += g * g;
                }
            }

            if (s.sampled) {
                const gO = s.gO, gOB = s.gOB;
                for (let k = 0; k < s.outTouchedList.length; k++) {
                    const tok = s.outTouchedList[k];
                    const o = tok * H;
                    for (let h = 0; h < H; h++) {
                        const g = gO[o + h];
                        sumSquares += g * g;
                    }
                    sumSquares += gOB[tok] * gOB[tok];
                }
            }

            // GPU-resident output layer: its gradient norm was computed on the
            // GPU, so the global clip still sees every parameter.
            if (gpuOut) sumSquares += gpuOut.sumSquares;

            const norm = Math.sqrt(sumSquares) * scale;
            const clip = norm > s.maxGradNorm ? s.maxGradNorm / norm : 1;
            const factor = scale * clip;

            adam.step++;
            const b1 = adam.beta1, b2 = adam.beta2, eps = adam.epsilon;
            const omb1 = 1 - b1, omb2 = 1 - b2;
            const c1 = 1 - Math.pow(b1, adam.step);
            const c2 = 1 - Math.pow(b2, adam.step);
            const stepSize = learningRate / c1;
            const invC2 = 1 / c2;

            if (gpuOut) {
                gpuOut.gpu.adamStepOutput({factor, stepSize, invC2, b1, omb1, b2, omb2, eps});
                gpuOut.sumSquares = 0;
            }

            // Identical arithmetic to the previous per-element helper, written
            // as plain loops so the engine can keep everything in registers.
            for (let k = 0; k < denseCount; k++) {
                const param = dense[k][0], grad = dense[k][1];
                const m = dense[k][2], v = dense[k][3];
                const n = param.length;

                for (let i = 0; i < n; i++) {
                    const g = grad[i] * factor;
                    const mi = b1 * m[i] + omb1 * g;
                    const vi = b2 * v[i] + omb2 * g * g;
                    m[i] = mi;
                    v[i] = vi;
                    param[i] -= stepSize * mi / (Math.sqrt(vi * invC2) + eps);
                    grad[i] = 0;
                }
            }

            const emb = f.emb, gEmb = s.gEmb, embM = adam.m.emb, embV = adam.v.emb;
            for (let k = 0; k < s.touchedList.length; k++) {
                const tokenID = s.touchedList[k];
                const o = tokenID * E;
                for (let e = 0; e < E; e++) {
                    const i = o + e;
                    const g = gEmb[i] * factor;
                    const mi = b1 * embM[i] + omb1 * g;
                    const vi = b2 * embV[i] + omb2 * g * g;
                    embM[i] = mi;
                    embV[i] = vi;
                    emb[i] -= stepSize * mi / (Math.sqrt(vi * invC2) + eps);
                    gEmb[i] = 0;
                }
                s.touched[tokenID] = 0;
            }
            s.touchedList.length = 0;

            // Sparse ("lazy") Adam for the output layer: only rows that were
            // candidates in this batch move; other rows keep their moments.
            if (s.sampled) {
                const oW = f.oW, oB = f.oB, gO = s.gO, gOB = s.gOB;
                const mW = adam.m.oW, vW = adam.v.oW, mB = adam.m.oB, vB = adam.v.oB;

                for (let k = 0; k < s.outTouchedList.length; k++) {
                    const tok = s.outTouchedList[k];
                    const o = tok * H;

                    for (let h = 0; h < H; h++) {
                        const i = o + h;
                        const g = gO[i] * factor;
                        const mi = b1 * mW[i] + omb1 * g;
                        const vi = b2 * vW[i] + omb2 * g * g;
                        mW[i] = mi;
                        vW[i] = vi;
                        oW[i] -= stepSize * mi / (Math.sqrt(vi * invC2) + eps);
                        gO[i] = 0;
                    }

                    const gb = gOB[tok] * factor;
                    const mb = b1 * mB[tok] + omb1 * gb;
                    const vb = b2 * vB[tok] + omb2 * gb * gb;
                    mB[tok] = mb;
                    vB[tok] = vb;
                    oB[tok] -= stepSize * mb / (Math.sqrt(vb * invC2) + eps);
                    gOB[tok] = 0;
                    s.outTouched[tok] = 0;
                }
                s.outTouchedList.length = 0;
            }

            return norm;
        }

        // --------------------------------------------------
        // Optimizer step, mini-batches and sampled softmax
        // --------------------------------------------------

        // Applies the accumulated gradients (Adam or SGD) and clears them.
        // `scale` turns the summed gradient into the mean-loss gradient.
        applyOptimizerStep(f, s, learningRate, scale) {
            const E = f.E, emb = f.emb;
            const gUW = s.gUW, gUR = s.gUR, gUB = s.gUB;
            const gRW = s.gRW, gRR = s.gRR, gRB = s.gRB;
            const gCW = s.gCW, gCR = s.gCR, gCB = s.gCB;
            const gEmb = s.gEmb;

            if (s.optimizer === "adam") {
                s.lastGradNorm = this.applyAdamStep(f, s, learningRate, scale);
            } else {
                this.applyClippedUpdate(f.uW, gUW, learningRate, scale);
                this.applyClippedUpdate(f.uR, gUR, learningRate, scale);
                this.applyClippedUpdate(f.uB, gUB, learningRate, scale);
                this.applyClippedUpdate(f.rW, gRW, learningRate, scale);
                this.applyClippedUpdate(f.rR, gRR, learningRate, scale);
                this.applyClippedUpdate(f.rB, gRB, learningRate, scale);
                this.applyClippedUpdate(f.cW, gCW, learningRate, scale);
                this.applyClippedUpdate(f.cR, gCR, learningRate, scale);
                this.applyClippedUpdate(f.cB, gCB, learningRate, scale);
                this.applyClippedUpdate(f.oW, s.gO, learningRate, scale);
                this.applyClippedUpdate(f.oB, s.gOB, learningRate, scale);

                for (let i = 0; i < s.touchedList.length; i++) {
                    const tokenID = s.touchedList[i];
                    const o = tokenID * E;

                    for (let e = 0; e < E; e++) {
                        let v = gEmb[o + e] * scale;
                        if (v > 5) v = 5; else if (v < -5) v = -5;
                        emb[o + e] -= learningRate * v;
                        gEmb[o + e] = 0;
                    }

                    s.touched[tokenID] = 0;
                }
                s.touchedList.length = 0;
            }

            // Plain-SGD with sampled softmax uses the dense update above;
            // just reset the sparse bookkeeping.
            if (s.outTouchedList.length > 0) {
                for (let k = 0; k < s.outTouchedList.length; k++) s.outTouched[s.outTouchedList[k]] = 0;
                s.outTouchedList.length = 0;
            }
        }

        // Applies one optimizer update for everything accumulated so far.
        flushBatch(f, s, learningRate) {
            if (s.pendingTargets <= 0) return;

            const started = s.prof ? now() : 0;
            if (s.gpuFull) {
                this.applyGpuFullStep(f, s, learningRate, 1 / s.pendingTargets);
            } else {
                this.applyOptimizerStep(f, s, learningRate, 1 / s.pendingTargets);
            }
            // The GPU applied (part of) this update: its copies are the newest.
            if (s.gpuOut && s.gpuOut.ctx) {
                s.gpuOut.ctx.cpuStale = true;
                s.gpuOut.ctx.updatesSinceSync++;
            }
            s.pendingTargets = 0;
            for (let e = 0; e < f.E; e++) f.emb[e] = 0;
            if (s.prof) s.prof.optimizer += now() - started;
        }

        // Sampling tables for sampled softmax. `config.counts` holds how often
        // each token is a training target; negatives are drawn from
        // (count + 1)^0.75 so frequent tokens are drawn more, but every
        // ordinary token (not PAD/BOS) can still appear.
        createSampledState(f, maxSteps, config) {
            const V = f.V, H = f.H;
            const K = config.negatives;
            const weights = new Float64Array(V);
            const cdf = new Float64Array(V);
            let total = 0;

            for (let token = 0; token < V; token++) {
                if (token !== 0 && token !== 2) {
                    const count = config.counts ? config.counts[token] : 0;
                    weights[token] = Math.pow(count + 1, 0.75);
                }
                total += weights[token];
                cdf[token] = total;
            }

            const q = new Float64Array(V);
            for (let token = 0; token < V; token++) q[token] = weights[token] / total;

            const capacity = K + maxSteps;

            return {
                K, total, cdf, q,
                random: this.seededRandom(Number.isFinite(config.seed) ? config.seed : 12345),
                cand: new Int32Array(capacity),
                candPos: new Int32Array(V).fill(-1),
                logQ: new Float64Array(capacity),
                cB: new Float64Array(capacity),
                cW: new Float64Array(capacity * H),
                gW: new Float64Array(capacity * H),
                gB: new Float64Array(capacity),
                score: new Float64Array(4 * capacity)
            };
        }

        // One negative token, never PAD or BOS (they have zero weight).
        sampleToken(sm) {
            const x = sm.random() * sm.total;
            const cdf = sm.cdf;
            let lo = 0, hi = cdf.length - 1;

            while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (cdf[mid] > x) hi = mid; else lo = mid + 1;
            }

            return lo;
        }

        // Softmax over the n candidate scores at score[off ...], turned into
        // the gradient (probability - one-hot) in place. Returns the loss.
        sampledSoftmaxDelta(score, off, n, targetIdx) {
            let maximum = -Infinity;
            for (let c = 0; c < n; c++) {
                if (score[off + c] > maximum) maximum = score[off + c];
            }

            if (!Number.isFinite(maximum)) {
                throw new Error("Model generated an invalid output score.");
            }

            let total = 0;
            for (let c = 0; c < n; c++) {
                const e = Math.exp(score[off + c] - maximum);
                score[off + c] = e;
                total += e;
            }

            if (!Number.isFinite(total) || total <= 0) {
                throw new Error("Could not calculate output probabilities.");
            }

            const inverse = 1 / total;
            for (let c = 0; c < n; c++) score[off + c] *= inverse;

            const loss = -Math.log(Math.max(score[off + targetIdx], 1e-12));
            score[off + targetIdx] -= 1;
            return loss;
        }

        // Output layer for one sequence using sampled softmax. Candidates are
        // the sequence's own target tokens plus K sampled tokens, shared by
        // every position. Scores get the usual log-expected-count correction
        // so the sampled loss approximates the full softmax loss. Adds to
        // gO / gOB (touched rows only) and dhOut. Returns the summed loss.
        sampledOutputPass(f, s, tokenIDs, M, Hs) {
            const H = f.H, oW = f.oW, oB = f.oB;
            const sm = s.sampled;
            const outPos = s.outPos, dh = s.dhOut;
            const candPos = sm.candPos, cand = sm.cand, logQ = sm.logQ;
            const cW = sm.cW, cB = sm.cB, gW = sm.gW, gB = sm.gB, score = sm.score;

            let n = 0;

            for (let g = 0; g < M; g++) {
                const token = tokenIDs[outPos[g] + 1];
                if (candPos[token] < 0) { candPos[token] = n; cand[n++] = token; }
            }

            for (let i = 0; i < sm.K; i++) {
                const token = this.sampleToken(sm);
                if (candPos[token] < 0) { candPos[token] = n; cand[n++] = token; }
            }

            // Gather the candidate rows into one compact matrix.
            const logK = Math.log(sm.K);
            for (let c = 0; c < n; c++) {
                const token = cand[c];
                const src = token * H, dst = c * H;
                for (let h = 0; h < H; h++) cW[dst + h] = oW[src + h];
                cB[c] = oB[token];
                logQ[c] = logK + Math.log(sm.q[token]);
            }
            gW.fill(0, 0, n * H);
            gB.fill(0, 0, n);

            let totalLoss = 0;
            const cap = sm.score.length / 4;
            let g = 0;

            // 4 positions at a time: every candidate row is loaded once per
            // 4 positions instead of once per position.
            for (; g + 4 <= M; g += 4) {
                const b0 = outPos[g] * H, b1 = outPos[g + 1] * H;
                const b2 = outPos[g + 2] * H, b3 = outPos[g + 3] * H;
                const o1 = cap, o2 = 2 * cap, o3 = 3 * cap;

                for (let c = 0; c < n; c++) {
                    const row = c * H;
                    const base = cB[c] - logQ[c];
                    let v0 = base, v1 = base, v2 = base, v3 = base;

                    for (let h = 0; h < H; h++) {
                        const w = cW[row + h];
                        v0 += w * Hs[b0 + h]; v1 += w * Hs[b1 + h];
                        v2 += w * Hs[b2 + h]; v3 += w * Hs[b3 + h];
                    }

                    score[c] = v0; score[o1 + c] = v1; score[o2 + c] = v2; score[o3 + c] = v3;
                }

                totalLoss += this.sampledSoftmaxDelta(score, 0, n, candPos[tokenIDs[outPos[g] + 1]]);
                totalLoss += this.sampledSoftmaxDelta(score, o1, n, candPos[tokenIDs[outPos[g + 1] + 1]]);
                totalLoss += this.sampledSoftmaxDelta(score, o2, n, candPos[tokenIDs[outPos[g + 2] + 1]]);
                totalLoss += this.sampledSoftmaxDelta(score, o3, n, candPos[tokenIDs[outPos[g + 3] + 1]]);

                for (let c = 0; c < n; c++) {
                    const d0 = score[c], d1 = score[o1 + c], d2 = score[o2 + c], d3 = score[o3 + c];
                    if (d0 === 0 && d1 === 0 && d2 === 0 && d3 === 0) continue;

                    gB[c] += d0 + d1 + d2 + d3;
                    const row = c * H;

                    for (let h = 0; h < H; h++) {
                        const w = cW[row + h];
                        gW[row + h] += d0 * Hs[b0 + h] + d1 * Hs[b1 + h] + d2 * Hs[b2 + h] + d3 * Hs[b3 + h];
                        dh[b0 + h] += w * d0; dh[b1 + h] += w * d1;
                        dh[b2 + h] += w * d2; dh[b3 + h] += w * d3;
                    }
                }
            }

            // Remaining 1-3 positions, one at a time.
            for (; g < M; g++) {
                const t = outPos[g];
                const b = t * H;

                for (let c = 0; c < n; c++) {
                    const row = c * H;
                    let v = cB[c] - logQ[c];
                    for (let h = 0; h < H; h++) v += cW[row + h] * Hs[b + h];
                    score[c] = v;
                }

                totalLoss += this.sampledSoftmaxDelta(score, 0, n, candPos[tokenIDs[t + 1]]);

                for (let c = 0; c < n; c++) {
                    const d = score[c];
                    if (d === 0) continue;

                    gB[c] += d;
                    const row = c * H;
                    for (let h = 0; h < H; h++) {
                        gW[row + h] += d * Hs[b + h];
                        dh[b + h] += cW[row + h] * d;
                    }
                }
            }

            // Scatter back into the global gradient rows.
            const gO = s.gO, gOB = s.gOB;
            for (let c = 0; c < n; c++) {
                const token = cand[c];
                const dst = token * H, src = c * H;
                for (let h = 0; h < H; h++) gO[dst + h] += gW[src + h];
                gOB[token] += gB[c];

                if (!s.outTouched[token]) {
                    s.outTouched[token] = 1;
                    s.outTouchedList.push(token);
                }
                candPos[token] = -1;
            }

            return totalLoss;
        }

        // param -= lr * clip(grad * scale); gradient is cleared as it goes.
        // (Legacy SGD update, kept for comparison and for the gradient checker.)
        applyClippedUpdate(param, grad, learningRate, scale) {
            for (let i = 0; i < param.length; i++) {
                let v = grad[i] * scale;
                if (v > 5) v = 5; else if (v < -5) v = -5;
                param[i] -= learningRate * v;
                grad[i] = 0;
            }
        }

        // One sequence of truncated BPTT on flat parameters. Returns mean loss.
        trainSequenceFlat(f, tokenIDs, learningRate, bpttLength, s, mask) {
            return this.runGeneratorSync(
                this.trainSequenceGen(f, tokenIDs, learningRate, bpttLength, s, null, mask)
            );
        }

        // Resumable version: yields a signal every ~20 ms of work (checked once
        // per time step in both the forward and backward passes). The final
        // parameter update is O(parameters) and runs without a break.
        //
        // `mask` (optional, length T): mask[t] = 1 means "predicting
        // tokenIDs[t + 1] is part of the loss". Unmasked positions (the user's
        // prompt) get no output-layer loss/gradient, but the GRU forward pass
        // and recurrent backpropagation still run through them, so the prompt
        // still shapes the hidden state and receives gradient from later
        // assistant tokens. Loss is averaged over masked targets only.
        *trainSequenceGen(f, tokenIDs, learningRate, bpttLength, s, clock, mask) {
            const V = f.V, E = f.E, H = f.H;
            const T = tokenIDs.length - 1;
            let targetCount = T;
            if (mask) {
                targetCount = 0;
                for (let t = 0; t < T; t++) targetCount += mask[t];
                if (targetCount === 0) return 0;
            }
            const ws = s.ws;
            const Hs = ws.Hs, Z = ws.Z, R = ws.R, N = ws.N, RH = ws.RH, zero = ws.zero;
            const emb = f.emb, uW = f.uW, uR = f.uR, rW = f.rW, rR = f.rR;
            const cW = f.cW, cR = f.cR;
            const gUW = s.gUW, gUR = s.gUR, gUB = s.gUB;
            const gRW = s.gRW, gRR = s.gRR, gRB = s.gRB;
            const gCW = s.gCW, gCR = s.gCR, gCB = s.gCB;
            const gEmb = s.gEmb;
            const GU = s.GU, GR = s.GR, GC = s.GC, dhOut = s.dhOut;
            const logits = s.logits;
            const hg = s.hg, upre = s.upre, rpre = s.rpre, cpre = s.cpre;
            const crg = s.crg, eg = s.eg;

            // Optional per-phase timing (browser wait is subtracted).
            const prof = s.prof;
            let markT = 0, markY = 0;
            if (prof) {
                markT = now();
                markY = clock ? clock.yielded : 0;
                prof.sequences++;
                prof.positions += T;
                prof.targets += targetCount;
            }
            const lap = key => {
                if (!prof) return;
                const t = now(), y = clock ? clock.yielded : 0;
                prof[key] += (t - markT) - (y - markY);
                markT = t;
                markY = y;
            };

            // Forward pass: cache the gates required by the GRU derivatives.
            for (let t = 0; t < T; t++) {
                if (clock && now() - clock.last >= 20) yield;
                this.gruStepFlat(
                    f, tokenIDs[t],
                    t === 0 ? zero : Hs,
                    t === 0 ? 0 : (t - 1) * H,
                    ws, t
                );
            }
            lap("forward");

            // Output layer for every assistant target, 4 positions at a time.
            // It only needs the stored hidden states, so it runs here, before
            // the GRU backward pass, which then just reads dhOut. Prompt
            // positions get no output-layer loss/gradient (dhOut stays 0).
            let totalLoss = 0;
            dhOut.fill(0, 0, T * H);

            const outPos = s.outPos;
            let M = 0;
            for (let t = 0; t < T; t++) {
                if (!mask || mask[t] === 1) outPos[M++] = t;
            }

            const buf = this.blockBufferFor(logits, V);
            let g = 0;

            // Sampled softmax handles every position in one go; the exact
            // loops below then have nothing left to do.
            if (s.sampled && M > 0) {
                totalLoss += this.sampledOutputPass(f, s, tokenIDs, M, Hs);
                g = M;
            }

            for (; g + 4 <= M; g += 4) {
                if (clock && now() - clock.last >= 20) yield;
                const t0 = outPos[g], t1 = outPos[g + 1], t2 = outPos[g + 2], t3 = outPos[g + 3];
                const b0 = t0 * H, b1 = t1 * H, b2 = t2 * H, b3 = t3 * H;

                this.scoresBlock4(f, Hs, b0, b1, b2, b3, buf);
                totalLoss += this.softmaxDeltaInPlace(buf, 0, V, tokenIDs[t0 + 1]);
                totalLoss += this.softmaxDeltaInPlace(buf, V, V, tokenIDs[t1 + 1]);
                totalLoss += this.softmaxDeltaInPlace(buf, 2 * V, V, tokenIDs[t2 + 1]);
                totalLoss += this.softmaxDeltaInPlace(buf, 3 * V, V, tokenIDs[t3 + 1]);
                this.outputGradBlock4(f, s, Hs, b0, b1, b2, b3, buf);
            }

            for (; g < M; g++) {
                if (clock && now() - clock.last >= 20) yield;
                const t = outPos[g];
                const b = t * H;

                this.logitsFlat(f, Hs, b, buf);
                totalLoss += this.softmaxDeltaInPlace(buf, 0, V, tokenIDs[t + 1]);
                this.outputGradBlock1(f, s, Hs, b, buf);
            }
            lap("output");

            // GRU backward pass + weight gradients (see backwardPhaseGen).
            yield* this.backwardPhaseGen(f, tokenIDs, bpttLength, s, clock, ws);
            if (prof) {
                markT = now();
                markY = clock ? clock.yielded : 0;
            }

            // Average gradients over trained (assistant) tokens, then clip.
            // With mini-batching the update waits for flushBatch().
            if (s.deferUpdate) {
                s.pendingTargets += targetCount;
            } else {
                this.applyOptimizerStep(f, s, learningRate, 1 / targetCount);
            }

            for (let e = 0; e < E; e++) emb[e] = 0;
            lap("optimizer");

            return totalLoss / targetCount;
        }


        // GRU backward pass (BPTT windows) plus the deferred weight gradients
        // for ONE sequence. It reads the forward cache stored in `ws` and the
        // output-layer gradient in s.dhOut, and ADDS to the gradient buffers
        // in `s`. Shared by trainSequenceGen and the GPU mini-batch path.
        *backwardPhaseGen(f, tokenIDs, bpttLength, s, clock, ws) {
            const E = f.E, H = f.H;
            const T = tokenIDs.length - 1;
            const Hs = ws.Hs, Z = ws.Z, R = ws.R, N = ws.N, RH = ws.RH, zero = ws.zero;
            const uW = f.uW, uR = f.uR, rW = f.rW, rR = f.rR;
            const cW = f.cW, cR = f.cR;
            const gUW = s.gUW, gUR = s.gUR, gUB = s.gUB;
            const gRW = s.gRW, gRR = s.gRR, gRB = s.gRB;
            const gCW = s.gCW, gCR = s.gCR, gCB = s.gCB;
            const gEmb = s.gEmb;
            const GU = s.GU, GR = s.GR, GC = s.GC, dhOut = s.dhOut;
            const hg = s.hg, upre = s.upre, rpre = s.rpre, cpre = s.cpre;
            const crg = s.crg, eg = s.eg;
            let fut = s.fut, prevG = s.prevG;

            const prof = s.prof;
            let markT = 0, markY = 0;
            if (prof) {
                markT = now();
                markY = clock ? clock.yielded : 0;
            }
            const lap = key => {
                if (!prof) return;
                const t = now(), y = clock ? clock.yielded : 0;
                prof[key] += (t - markT) - (y - markY);
                markT = t;
                markY = y;
            };


            // Each BPTT window is differentiated independently. The hidden state
            // itself is passed forward, but gradients stop at each window boundary.
            for (let windowEnd = T; windowEnd > 0;) {
                const windowStart = Math.max(0, windowEnd - bpttLength);
                fut.fill(0);

                for (let t = windowEnd - 1; t >= windowStart; t--) {
                    if (clock && now() - clock.last >= 20) yield;
                    const base = t * H;
                    const hPrev = t === 0 ? zero : Hs;
                    const pOff = t === 0 ? 0 : (t - 1) * H;
                    const tok = tokenIDs[t];
                    const eo = tok * E;

                    // Gradient on h_t: from the future plus the output layer.
                    for (let h = 0; h < H; h++) hg[h] = fut[h] + dhOut[base + h];

                    // h = z * h_previous + (1-z) * candidate
                    for (let h = 0; h < H; h++) {
                        const z = Z[base + h];
                        const n = N[base + h];
                        const dh = hg[h];

                        upre[h] = dh * (hPrev[pOff + h] - n) * z * (1 - z);
                        cpre[h] = dh * (1 - z) * (1 - n * n);
                        crg[h] = 0;
                    }

                    // Backpropagate through the candidate's recurrent matrix:
                    // candidate uses reset_gate * previous_hidden.
                    // (Four matrix rows per pass: crg is read/written 4x less.)
                    let h = 0;
                    for (; h + 4 <= H; h += 4) {
                        const c0 = cpre[h], c1 = cpre[h + 1], c2 = cpre[h + 2], c3 = cpre[h + 3];
                        const w0 = h * H, w1 = w0 + H, w2 = w1 + H, w3 = w2 + H;
                        for (let j = 0; j < H; j++) {
                            crg[j] += cR[w0 + j] * c0 + cR[w1 + j] * c1 + cR[w2 + j] * c2 + cR[w3 + j] * c3;
                        }
                    }
                    for (; h < H; h++) {
                        const cp = cpre[h];
                        const wh = h * H;
                        for (let j = 0; j < H; j++) crg[j] += cR[wh + j] * cp;
                    }

                    // Reset-gate derivatives (needs every crg entry first).
                    for (let j = 0; j < H; j++) {
                        const r = R[base + j];
                        rpre[j] = crg[j] * hPrev[pOff + j] * r * (1 - r);
                        prevG[j] = hg[j] * Z[base + j];
                    }

                    // Bias gradients; keep the gate gradients of this step so
                    // the weight gradients can be accumulated in blocks later.
                    for (let k = 0; k < H; k++) {
                        const up = upre[k], rp = rpre[k], cp = cpre[k];
                        gUB[k] += up;
                        gRB[k] += rp;
                        gCB[k] += cp;
                        GU[base + k] = up;
                        GR[base + k] = rp;
                        GC[base + k] = cp;
                    }

                    // Recurrent contribution to the previous hidden state.
                    h = 0;
                    for (; h + 4 <= H; h += 4) {
                        const u0 = upre[h], u1 = upre[h + 1], u2 = upre[h + 2], u3 = upre[h + 3];
                        const r0 = rpre[h], r1 = rpre[h + 1], r2 = rpre[h + 2], r3 = rpre[h + 3];
                        const w0 = h * H, w1 = w0 + H, w2 = w1 + H, w3 = w2 + H;
                        for (let j = 0; j < H; j++) {
                            prevG[j] += uR[w0 + j] * u0 + uR[w1 + j] * u1 + uR[w2 + j] * u2 + uR[w3 + j] * u3 +
                                rR[w0 + j] * r0 + rR[w1 + j] * r1 + rR[w2 + j] * r2 + rR[w3 + j] * r3;
                        }
                    }
                    for (; h < H; h++) {
                        const up = upre[h], rp = rpre[h];
                        const wh = h * H;
                        for (let j = 0; j < H; j++) prevG[j] += uR[wh + j] * up + rR[wh + j] * rp;
                    }

                    for (let j = 0; j < H; j++) {
                        prevG[j] += crg[j] * R[base + j];
                    }

                    // The embedding receives gradients from update, reset, and candidate gates.
                    if (tok !== 0) {
                        eg.fill(0);

                        h = 0;
                        for (; h + 2 <= H; h += 2) {
                            const u0 = upre[h], u1 = upre[h + 1];
                            const r0 = rpre[h], r1 = rpre[h + 1];
                            const c0 = cpre[h], c1 = cpre[h + 1];
                            const a = h * E, b = a + E;
                            for (let e = 0; e < E; e++) {
                                eg[e] += uW[a + e] * u0 + rW[a + e] * r0 + cW[a + e] * c0 +
                                    uW[b + e] * u1 + rW[b + e] * r1 + cW[b + e] * c1;
                            }
                        }
                        for (; h < H; h++) {
                            const up = upre[h], rp = rpre[h], cp = cpre[h];
                            const a = h * E;
                            for (let e = 0; e < E; e++) {
                                eg[e] += uW[a + e] * up + rW[a + e] * rp + cW[a + e] * cp;
                            }
                        }

                        if (!s.touched[tok]) {
                            s.touched[tok] = 1;
                            s.touchedList.push(tok);
                        }

                        for (let e = 0; e < E; e++) gEmb[eo + e] += eg[e];
                    }

                    const swap = fut;
                    fut = prevG;
                    prevG = swap;
                }

                windowEnd = windowStart;
            }
            lap("backward");

            // Weight gradients, accumulated over all steps in blocks of 4:
            //   recurrent matrices:  gate gradient x previous hidden state
            //   input matrices:      gate gradient x input embedding
            // Step 0 has a zero previous state, and PAD inputs are skipped
            // (they carry no input gradient), exactly as before.
            for (let t = 1; t < T; t += 4) {
                if (clock && now() - clock.last >= 20) yield;
                this.recurrentGradBlock(s, Hs, RH, H, t, Math.min(4, T - t));
            }

            const inputSteps = s.inputSteps;
            let inputCount = 0;
            for (let t = 0; t < T; t++) {
                if (tokenIDs[t] !== 0) inputSteps[inputCount++] = t;
            }
            for (let i = 0; i < inputCount; i += 4) {
                if (clock && now() - clock.last >= 20) yield;
                this.inputGradBlock(s, f, tokenIDs, inputSteps, i, Math.min(4, inputCount - i));
            }
            lap("weightGrad");

            s.fut = fut;
            s.prevG = prevG;
        }

        // Trains one sequence with truncated backpropagation through time (BPTT).
        // Updates `model` in place, exactly like before.
        trainSequenceExample(model, tokenIDs, learningRate, bpttLength) {
            this.validateSequenceModel(model);

            const f = this.flattenModel(model);
            const state = this.createTrainingState(f, tokenIDs.length - 1, {optimizer: "sgd"});
            const loss = this.trainSequenceFlat(f, tokenIDs, learningRate, bpttLength, state);

            this.writeFlatToModel(f, model);
            this.invalidateModelCaches(model);

            return {
                loss,
                predictedTokens: tokenIDs.length - 1,
                updatedParameters: true
            };
        }


        // --------------------------------------------------
        // WebGPU helpers (evaluation + mini-batch training)
        // --------------------------------------------------

        // Forward pass of one sequence into `ws` (no output layer).
        *forwardPhaseGen(f, tokenIDs, ws, clock) {
            const T = tokenIDs.length - 1, H = f.H;
            for (let t = 0; t < T; t++) {
                if (clock && now() - clock.last >= 20) yield;
                this.gruStepFlat(
                    f, tokenIDs[t],
                    t === 0 ? ws.zero : ws.Hs,
                    t === 0 ? 0 : (t - 1) * H,
                    ws, t
                );
            }
        }

        // Creates the GPU engine for one job, or returns null (with a console
        // message) when it should not or cannot be used.
        async createGpuContext(V, H, wantEval, wantTrain) {
            if (!(wantEval || wantTrain)) return null;
            const defaults = this.trainingDefaults || {};
            const minVocab = Number.isFinite(defaults.gpuMinVocabulary) ? defaults.gpuMinVocabulary : 1000;

            if (V < minVocab) {
                console.log("GPU not used: the vocabulary (" + V + ") is below gpuMinVocabulary (" + minVocab + ").");
                return null;
            }

            try {
                const create = this.gpuFactory || (o => MyAIGPUKit.MyAIGPU.create(o));
                const budgetMB = Number.isFinite(defaults.gpuMemoryBudgetMB) ? defaults.gpuMemoryBudgetMB : 256;
                const gpu = await create({V, H, maxPositions: 4096, memoryBudgetMB: budgetMB, log: () => {},
                    pipeline: defaults.gpuPipeline !== false});
                return {
                    gpu, V, H,
                    evalOK: !!wantEval, evalChecked: false,
                    fwdOK: defaults.gpuForward !== false, fwdChecked: false,
                    wantTrain: !!wantTrain, trainOK: !!wantTrain,
                    resident: false,   // true while the GPU copy of the output weights is the newest
                    gruResident: false, // true while the GPU copy of the GRU weights is the newest
                    cpuStale: false,    // the GPU holds newer weights than the CPU arrays
                    syncFn: null,       // () => Promise: copies GPU weights back to the CPU arrays
                    abandoned: false,   // the GPU was given up entirely (device lost): the CPU finishes the run
                    fallback: null,     // {code, message, hint, ...} when the GPU backward pass was switched off
                    updatesSinceSync: 0,
                    backwardUsed: false,
                    chunkOpts: null
                };
            } catch (error) {
                console.log("GPU unavailable, using the CPU instead:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                return null;
            }
        }

        gpuEnsureWeights(ctx, f) {
            if (ctx.resident) return;
            ctx.gpu.uploadOutputWeights(f.oW, f.oB);
        }

        // Uploads the CPU copy of the GRU weights, unless the GPU copy is the
        // newer one (GPU backward training): then uploading would undo training.
        async gpuUploadGru(ctx, f) {
            if (ctx.gruResident) return;
            await ctx.gpu.uploadGruWeights(f);
        }

        // First use of the GPU forward pass: four sequences are run on the GPU and
        // on the CPU and every cached quantity is compared. A mismatch switches
        // the GPU forward pass off (the CPU forward is used instead).
        async gpuForwardGuard(f, sequences, ws, clock, ctx) {
            if (ctx.fwdChecked) return ctx.fwdOK;
            ctx.fwdChecked = true;
            if (!ctx.fwdOK) return false;

            try {
                await this.gpuUploadGru(ctx, f);
                const probe = sequences.slice(0, 4);
                const dims = ctx.gpu.runForward(probe);
                const cache = await ctx.gpu.readCache(dims);
                const H = f.H;
                // WebGPU uses Float32 while the CPU reference uses Float64.
                // A 0.002 normalized tolerance is also used by the independent
                // GPU backward-gradient check below. Keep the backward check as
                // a separate gate: passing forward alone never enables fused training.
                const forwardTolerance = 2e-3;
                const planeNames = ["Hs", "Z", "R", "N", "RH"];
                const planeWorst = new Float64Array(planeNames.length);
                let ok = true, worst = 0, worstPlane = "none";

                for (let b = 0; b < probe.length; b++) {
                    const T = probe[b].tokens.length - 1;
                    await this.runGenerator(this.forwardPhaseGen(f, probe[b].tokens, ws, clock), clock);
                    const planes = [ws.Hs, ws.Z, ws.R, ws.N, ws.RH];
                    for (let k = 0; k < 5; k++) {
                        const off = k * dims.S + b * dims.maxT * H;
                        const c = MyAIGPUKit.compareArrays(
                            "forward " + planeNames[k],
                            cache.subarray(off, off + T * H),
                            planes[k].subarray(0, T * H),
                            forwardTolerance
                        );
                        planeWorst[k] = Math.max(planeWorst[k], c.normalised);
                        if (c.normalised > worst) {
                            worst = c.normalised;
                            worstPlane = planeNames[k];
                        }
                        if (!c.pass) ok = false;
                    }
                }

                const planeSummary = planeNames.map((name, i) =>
                    name + "=" + planeWorst[i].toExponential(3)
                ).join(", ");

                if (!ok) {
                    console.log("GPU forward self-check FAILED (worst normalized error " +
                        worst.toExponential(6) + " in " + worstPlane +
                        "; tolerance " + forwardTolerance + "; per-plane: " + planeSummary +
                        "). Using the CPU for the GRU forward pass instead.");
                    ctx.fwdOK = false;
                } else {
                    console.log("GPU forward self-check PASSED (worst normalized error " +
                        worst.toExponential(6) + " in " + worstPlane +
                        "; tolerance " + forwardTolerance + "; per-plane: " + planeSummary + ").");
                }
                return ctx.fwdOK;
            } catch (error) {
                console.log("GPU forward pass unavailable, using the CPU for it:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                ctx.fwdOK = false;
                return false;
            }
        }

        // GRU forward on the CPU, output-layer scoring on the GPU. onRow(sequenceIndex,
        // position, loss, rank) is called for every assistant target.
        async scoreSequencesGPU(f, sequences, ws, clock, ctx, wantRank, onRow) {
            const gpu = ctx.gpu, H = f.H;
            this.gpuEnsureWeights(ctx, f);

            // Everything on the GPU: forward pass and scoring.
            if (ctx.fwdOK && await this.gpuForwardGuard(f, sequences, ws, clock, ctx)) {
                await this.gpuUploadGru(ctx, f);
                const BLOCK = 1024;
                for (let s0 = 0; s0 < sequences.length; s0 += BLOCK) {
                    const res = await gpu.evalSequences(sequences.slice(s0, s0 + BLOCK), {rank: wantRank});
                    for (let r = 0; r < res.lossPerRow.length; r++) {
                        onRow(s0 + res.owner[r], res.tpos[r], res.lossPerRow[r], wantRank ? res.rank[r] : 0);
                    }
                    await this.maybeYield(clock);
                }
                return;
            }

            const P = gpu.maxPositions;
            const hbuf = new Float32Array(P * H);
            const tbuf = new Uint32Array(P);
            const owner = new Int32Array(P);
            const tpos = new Int32Array(P);
            let n = 0;

            const flush = async () => {
                if (n === 0) return;
                const res = await gpu.evalRows(hbuf.subarray(0, n * H), tbuf.subarray(0, n), {rank: wantRank});
                for (let r = 0; r < n; r++) {
                    onRow(owner[r], tpos[r], res.lossPerRow[r], wantRank ? res.rank[r] : 0);
                }
                n = 0;
            };

            for (let i = 0; i < sequences.length; i++) {
                const tokens = sequences[i].tokens, mask = sequences[i].targetMask;
                const T = tokens.length - 1;
                await this.runGenerator(this.forwardPhaseGen(f, tokens, ws, clock), clock);

                for (let t = 0; t < T; t++) {
                    if (mask && mask[t] !== 1) continue;
                    if (n === P) await flush();
                    const src = t * H, dst = n * H;
                    for (let h = 0; h < H; h++) hbuf[dst + h] = ws.Hs[src + h];
                    tbuf[n] = tokens[t + 1];
                    owner[n] = i;
                    tpos[n] = t;
                    n++;
                }

                await this.maybeYield(clock);
            }

            await flush();
        }

        // First GPU evaluation of a job: one sequence is scored on both the
        // CPU and the GPU. A mismatch switches GPU evaluation off.
        async gpuEvalGuard(f, sequences, ws, clock, ctx) {
            if (ctx.evalChecked) return ctx.evalOK;
            ctx.evalChecked = true;

            try {
                if (ctx.cpuStale && ctx.syncFn) await ctx.syncFn();
                const seq = sequences[0];
                let gpuLoss = 0;
                await this.scoreSequencesGPU(f, [seq], ws, clock, ctx, false, (i, t, loss) => { gpuLoss += loss; });
                gpuLoss /= seq.targetCount;
                const cpuLoss = this.evaluateSequenceFlat(f, seq.tokens, ws, new Float64Array(f.V), seq.targetMask);
                const ok = Number.isFinite(gpuLoss) &&
                    Math.abs(gpuLoss - cpuLoss) <= 1e-3 * Math.max(1, Math.abs(cpuLoss));

                if (!ok) {
                    console.log("GPU evaluation self-check FAILED (GPU " + gpuLoss + " vs CPU " + cpuLoss +
                        "). Using the CPU instead.");
                    ctx.evalOK = false;
                }
                return ctx.evalOK;
            } catch (error) {
                console.log("GPU evaluation failed, using the CPU instead:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                ctx.evalOK = false;
                return false;
            }
        }

        // Mean over sequences of each sequence's mean assistant loss (the same
        // number as the CPU evaluateAll). Returns null when the GPU can't be used.
        async evaluateAllGPU(f, sequences, ws, clock, ctx) {
            if (!(await this.gpuEvalGuard(f, sequences, ws, clock, ctx))) return null;
            const sums = new Float64Array(sequences.length);

            try {
                await this.scoreSequencesGPU(f, sequences, ws, clock, ctx, false, (i, t, loss) => { sums[i] += loss; });
            } catch (error) {
                console.log("GPU evaluation failed, using the CPU instead:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                ctx.evalOK = false;
                return null;
            }

            let total = 0;
            for (let i = 0; i < sequences.length; i++) {
                total += sequences[i].targetCount > 0 ? sums[i] / sequences[i].targetCount : 0;
            }
            return total / sequences.length;
        }

        // Same result object as computeSequenceMetrics, scored on the GPU.
        async computeSequenceMetricsGPU(f, sequences, ws, clock, ctx) {
            if (!(await this.gpuEvalGuard(f, sequences, ws, clock, ctx))) return null;
            const V = f.V;
            let tokens = 0, totalLoss = 0, top1 = 0, top5 = 0, unknownTargets = 0, startHits = 0;

            try {
                await this.scoreSequencesGPU(f, sequences, ws, clock, ctx, true, (i, t, loss, rank) => {
                    const seq = sequences[i];
                    totalLoss += loss;
                    if (t + 1 === seq.responseStart && rank === 0) startHits++;
                    if (rank === 0) top1++;
                    if (rank < 5) top5++;
                    if (seq.tokens[t + 1] === 1) unknownTargets++;
                    tokens++;
                });
            } catch (error) {
                console.log("GPU evaluation failed, using the CPU instead:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                ctx.evalOK = false;
                return null;
            }

            const loss = totalLoss / tokens;
            const choices = V - 2;

            return {
                examples: sequences.length,
                tokens,
                loss,
                perplexity: Math.exp(loss),
                top1Accuracy: top1 / tokens,
                top5Accuracy: top5 / tokens,
                responseStartAccuracy: startHits / sequences.length,
                unknownTargetRate: unknownTargets / tokens,
                chanceLoss: Math.log(choices),
                chanceTop1Accuracy: 1 / choices
            };
        }

        // Forward pass of every sequence in `batch` (one workspace each), then ONE
        // GPU call for the whole mini-batch's output layer (loss, dH, gradients).
        async gpuForwardAndOutput(f, batch, s, clock, ctx) {
            const H = f.H, B = batch.length;
            const prof = s.prof;
            let markT = prof ? now() : 0, markY = clock ? clock.yielded : 0;
            const lap = key => {
                if (!prof) return;
                const t = now(), y = clock ? clock.yielded : 0;
                prof[key] += (t - markT) - (y - markY);
                markT = t;
                markY = y;
            };

            while (s.batchWs.length < B) s.batchWs.push(this.createStepBuffers(H, s.maxSteps));

            // GRU forward + output layer entirely on the GPU; only the cached gate
            // values come back (the CPU backward pass needs them).
            if (ctx.fwdOK && await this.gpuForwardGuard(f, batch, s.ws, clock, ctx)) {
                await this.gpuUploadGru(ctx, f);
                const res = await ctx.gpu.forwardOutput(batch, {sumSquares: true});
                lap("output");
                const cache = await ctx.gpu.readCache(res.dims);
                const dims = res.dims;
                for (let i = 0; i < B; i++) {
                    const T = batch[i].tokens.length - 1, ws = s.batchWs[i];
                    const planes = [ws.Hs, ws.Z, ws.R, ws.N, ws.RH];
                    for (let k = 0; k < 5; k++) {
                        const off = k * dims.S + i * dims.maxT * H;
                        planes[k].set(cache.subarray(off, off + T * H));
                    }
                }
                lap("forward");
                return {res, M: res.M};
            }

            let M = 0;
            for (let i = 0; i < B; i++) {
                await this.runGenerator(this.forwardPhaseGen(f, batch[i].tokens, s.batchWs[i], clock), clock);
                M += batch[i].targetCount;
            }
            lap("forward");

            const hidden = new Float32Array(M * H);
            const targets = new Uint32Array(M);
            let r = 0;
            for (let i = 0; i < B; i++) {
                const tokens = batch[i].tokens, mask = batch[i].targetMask, Hs = s.batchWs[i].Hs;
                const T = tokens.length - 1;
                for (let t = 0; t < T; t++) {
                    if (mask[t] !== 1) continue;
                    const src = t * H, dst = r * H;
                    for (let h = 0; h < H; h++) hidden[dst + h] = Hs[src + h];
                    targets[r++] = tokens[t + 1];
                }
            }

            const res = await ctx.gpu.outputLayerBatch(hidden, targets, {sumSquares: true});
            lap("output");
            return {res, M};
        }

        // Runs once before GPU training starts: the GPU output layer for the first
        // sequence is compared with the CPU reference. Nothing is updated.
        async gpuTrainingGuard(f, s, seq, clock, ctx) {
            try {
                const H = f.H, V = f.V;
                const {res} = await this.gpuForwardAndOutput(f, [seq], s, clock, ctx);
                const T = seq.tokens.length - 1;
                const hid = new Float64Array(seq.targetCount * H);
                const tg = new Uint32Array(seq.targetCount);
                let r = 0;

                for (let t = 0; t < T; t++) {
                    if (seq.targetMask[t] !== 1) continue;
                    hid.set(s.batchWs[0].Hs.subarray(t * H, (t + 1) * H), r * H);
                    tg[r++] = seq.tokens[t + 1];
                }

                const ref = MyAIGPUKit.cpuOutputLayerReference(f.oW, f.oB, V, H, hid, tg);
                let refSq = 0;
                for (let i = 0; i < ref.gO.length; i++) refSq += ref.gO[i] * ref.gO[i];
                for (let i = 0; i < ref.gOB.length; i++) refSq += ref.gOB[i] * ref.gOB[i];

                const eLoss = MyAIGPUKit.compareArrays("loss", res.lossPerRow, ref.lossPerRow, 1e-3);
                const eDH = MyAIGPUKit.compareArrays("dH", res.dH, ref.dH, 1e-3);
                const sqOK = Number.isFinite(res.sumSquares) &&
                    Math.abs(res.sumSquares - refSq) <= 1e-3 * Math.max(refSq, 1e-12);

                ctx.gpu.clearGradients();

                if (!(eLoss.pass && eDH.pass && sqOK)) {
                    console.log("GPU training self-check FAILED (loss " + eLoss.normalised + ", dH " + eDH.normalised +
                        ", grad norm " + res.sumSquares + " vs " + refSq + "). Using the CPU instead.");
                    return false;
                }
                return true;
            } catch (error) {
                try { ctx.gpu.clearGradients(); } catch (e) { /* ignore */ }
                console.log("GPU training failed its start-up check, using the CPU instead:",
                    error && error.message ? String(error.message).split("\n")[0] : error);
                return false;
            }
        }


        // --------------------------------------------------
        // GPU backward training (fused forward / output / BPTT / weight grads)
        // --------------------------------------------------

        // Start-up check, run once before any update. A probe batch goes through
        //   (1) the GPU backward pass as ONE chunk,
        //   (2) the same batch split into several chunks (gradients must match (1)),
        //   (3) the CPU backward pass, fed with the SAME output-layer gradient, so
        //       only the GRU backward is compared with (1).
        // Compared: dense GRU gradients, output-layer gradients, aggregated
        // embedding gradients, per-sequence losses and the gradient norm.
        // Nothing is applied.
        async gpuBackwardGuard(f, s, sequences, clock, ctx, bpttLength) {
            const gpu = ctx.gpu;
            try {
                if (!ctx.fwdOK) {
                    console.log("GPU backward skipped: it needs the GPU forward pass.");
                    return false;
                }
                const H = f.H, E = f.E;
                const probe = sequences.slice(0, Math.min(6, sequences.length));
                await gpu.uploadGruWeights(f);
                gpu.uploadOutputWeights(f.oW, f.oB);
                await gpu._ensureBackward();

                const run = async extra => {
                    gpu.clearAllGradients();
                    const emb = new Map();
                    const res = await gpu.trainBatchFull(probe, {
                        bptt: bpttLength, debug: true, sortByLength: false, fast: false, ...extra,
                        onChunk: info => {
                            for (let k = 0; k < info.order.length; k++) {
                                const tokens = probe[info.order[k]].tokens, T = tokens.length - 1;
                                for (let t = 0; t < T; t++) {
                                    if (tokens[t] === 0) continue;
                                    let row = emb.get(tokens[t]);
                                    if (!row) { row = new Float64Array(E); emb.set(tokens[t], row); }
                                    const src = (k * info.maxT + t) * E;
                                    for (let e = 0; e < E; e++) row[e] += info.dEmb[src + e];
                                }
                            }
                        }
                    });
                    gpu.clearAllGradients();
                    return {res, emb};
                };

                const whole = await run({});
                const maxT = whole.res.dims.maxT;

                // (3) CPU reference
                let maxSteps = 1;
                for (const q of probe) maxSteps = Math.max(maxSteps, q.tokens.length - 1);
                const st = this.createTrainingState(f, maxSteps, {optimizer: "adam"});
                for (let i = 0; i < probe.length; i++) {
                    const tokens = probe[i].tokens, T = tokens.length - 1;
                    const ws = this.createStepBuffers(H, maxSteps);
                    await this.runGenerator(this.forwardPhaseGen(f, tokens, ws, clock), clock);
                    st.dhOut.fill(0);
                    for (let t = 0; t < T; t++) {
                        const src = (i * maxT + t) * H;
                        for (let h = 0; h < H; h++) st.dhOut[t * H + h] = whole.res.debug.dhFull[src + h];
                    }
                    await this.runGenerator(this.backwardPhaseGen(f, tokens, bpttLength, st, clock, ws), clock);
                }

                const names = ["uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB"];
                const gname = k => "g" + k[0].toUpperCase() + k.slice(1);
                let n = 0;
                for (const k of names) n += st[gname(k)].length;
                const ref = new Float64Array(n);
                let o = 0, sq = 0;
                for (const k of names) {
                    const g = st[gname(k)];
                    ref.set(g, o);
                    o += g.length;
                    for (let i = 0; i < g.length; i++) sq += g[i] * g[i];
                }
                const eDense = MyAIGPUKit.compareArrays("GRU gradients", whole.res.debug.gg, ref, 2e-3);

                const flat = map => {
                    const keys = Array.from(map.keys()).sort((a, b) => a - b);
                    const vals = [];
                    for (const k of keys) for (const v of map.get(k)) vals.push(v);
                    return {keys, vals};
                };
                const wholeEmb = flat(whole.emb);
                const refKeys = st.touchedList.slice().sort((a, b) => a - b);
                const refEmb = [];
                for (const tok of refKeys) for (let e = 0; e < E; e++) refEmb.push(st.gEmb[tok * E + e]);
                const rowsMatch = wholeEmb.keys.join() === refKeys.join();
                const eEmb = rowsMatch ? MyAIGPUKit.compareArrays("embedding gradients", wholeEmb.vals, refEmb, 2e-3) : {pass: false, normalised: "row sets differ"};
                const sqOK = Number.isFinite(whole.res.sumSqGru) &&
                    Math.abs(whole.res.sumSqGru - sq) <= 2e-3 * Math.max(sq, 1e-12);

                if (!(eDense.pass && eEmb.pass && rowsMatch && sqOK)) {
                    console.log("GPU backward self-check FAILED (GRU gradients " + eDense.normalised +
                        ", embedding gradients " + eEmb.normalised + ", norm " + whole.res.sumSqGru + " vs " + sq +
                        "). Using the CPU backward pass instead.");
                    return false;
                }

                // (2) chunked == unchunked
                let chunkNote = "single probe sequence, chunking not exercised";
                if (probe.length >= 2) {
                    const split = await run({maxChunkSequences: Math.max(1, Math.floor(probe.length / 3))});
                    const sEmb = flat(split.emb);
                    const eC1 = MyAIGPUKit.compareArrays("chunked GRU gradients", split.res.debug.gg, whole.res.debug.gg, 1e-4);
                    const eC2 = MyAIGPUKit.compareArrays("chunked output gradients", split.res.debug.gO, whole.res.debug.gO, 1e-4);
                    const eC2b = MyAIGPUKit.compareArrays("chunked output bias gradients", split.res.debug.gOB, whole.res.debug.gOB, 1e-4);
                    const eC3 = sEmb.keys.join() === wholeEmb.keys.join()
                        ? MyAIGPUKit.compareArrays("chunked embedding gradients", sEmb.vals, wholeEmb.vals, 1e-4)
                        : {pass: false, normalised: "row sets differ"};
                    const eC4 = MyAIGPUKit.compareArrays("chunked losses", split.res.seqLoss, whole.res.seqLoss, 1e-4);
                    const normWhole = Math.sqrt(whole.res.sumSqOut + whole.res.sumSqGru);
                    const normSplit = Math.sqrt(split.res.sumSqOut + split.res.sumSqGru);
                    const normOK = Math.abs(normSplit - normWhole) <= 1e-4 * Math.max(normWhole, 1e-12);
                    if (split.res.chunks < 2 || !(eC1.pass && eC2.pass && eC2b.pass && eC3.pass && eC4.pass && normOK)) {
                        console.log("GPU backward chunk check FAILED (" + split.res.chunks + " chunks; GRU " + eC1.normalised +
                            ", output " + eC2.normalised + ", output bias " + eC2b.normalised +
                            ", embeddings " + eC3.normalised + ", loss " + eC4.normalised +
                            "). Chunked gradients must equal unchunked gradients; using the CPU backward pass instead.");
                        return false;
                    }
                    chunkNote = "chunked (" + split.res.chunks + " chunks) matches unchunked to " +
                        Math.max(eC1.normalised, eC2.normalised, eC2b.normalised).toExponential(1);

                    // (2b) padding-aware sub-batching: same sequences, grouped by length
                    // into chunks of different heights. Must give the same gradients too;
                    // if it does not, only this optimisation is switched off.
                    if (ctx.chunkOpts && ctx.chunkOpts.paddingPolicy && ctx.chunkOpts.paddingPolicy !== "off") {
                        const lensP = probe.map(q => q.tokens.length - 1);
                        if (Math.max(...lensP) === Math.min(...lensP)) {
                            chunkNote += "; padding-aware split not exercised (probe lengths are equal)";
                        } else {
                            const pad = await run({sortByLength: true, chunkOverheadRows: 0, maxChunksPerBatch: 64});
                            const pEmb = flat(pad.emb);
                            const parts = [
                                MyAIGPUKit.compareArrays("padding-aware GRU gradients", pad.res.debug.gg, whole.res.debug.gg, 1e-4),
                                MyAIGPUKit.compareArrays("padding-aware output gradients", pad.res.debug.gO, whole.res.debug.gO, 1e-4),
                                MyAIGPUKit.compareArrays("padding-aware output bias gradients", pad.res.debug.gOB, whole.res.debug.gOB, 1e-4),
                                MyAIGPUKit.compareArrays("padding-aware losses", pad.res.seqLoss, whole.res.seqLoss, 1e-4),
                                pEmb.keys.join() === wholeEmb.keys.join()
                                    ? MyAIGPUKit.compareArrays("padding-aware embedding gradients", pEmb.vals, wholeEmb.vals, 1e-4)
                                    : {pass: false, normalised: Infinity}
                            ];
                            const nP = Math.sqrt(pad.res.sumSqOut + pad.res.sumSqGru);
                            const nOK = Math.abs(nP - normWhole) <= 1e-4 * Math.max(normWhole, 1e-12);
                            if (pad.res.chunks < 2 || !parts.every(x => x.pass) || !nOK) {
                                ctx.chunkOpts.paddingPolicy = "off";
                                ctx.chunkOpts.chunkOverheadRows = undefined;
                                console.log("Padding-aware sub-batching switched off: " + pad.res.chunks +
                                    " length-sorted chunks did not reproduce the unchunked gradients (worst " +
                                    Math.max(...parts.map(x => Number(x.normalised) || 0)).toExponential(1) + ").");
                            } else {
                                chunkNote += "; padding-aware split (" + pad.res.chunks + " chunks) matches to " +
                                    Math.max(...parts.map(x => Number(x.normalised) || 0)).toExponential(1);
                            }
                        }
                    }
                }
                // (4) Engine 10 fast path: prepared batches, fused kernels, pipelined
                // chunks. Each part must reproduce the Engine 9 results; whatever does
                // not is switched off and the Engine 9 code keeps running.
                {
                    const want = ctx.fastRequest || {};
                    gpu.fast = {enabled: false, fused: false, pipeline: false, precompute: false, reason: null};
                    if (want.fused || want.pipeline || want.precompute) {
                        const tolSame = 2e-5;
                        const compareRuns = (got, ref, tol) => {
                            const parts = [
                                MyAIGPUKit.compareArrays("GRU gradients", got.res.debug.gg, ref.res.debug.gg, tol),
                                MyAIGPUKit.compareArrays("output gradients", got.res.debug.gO, ref.res.debug.gO, tol),
                                MyAIGPUKit.compareArrays("output bias gradients", got.res.debug.gOB, ref.res.debug.gOB, tol),
                                MyAIGPUKit.compareArrays("losses", got.res.seqLoss, ref.res.seqLoss, tol)
                            ];
                            const ge = flat(got.emb), re = flat(ref.emb);
                            parts.push(ge.keys.join() === re.keys.join()
                                ? MyAIGPUKit.compareArrays("embedding gradients", ge.vals, re.vals, tol)
                                : {pass: false, normalised: Infinity});
                            const normOK = Math.abs(got.res.sumSqOut - ref.res.sumSqOut) <= tol * Math.max(ref.res.sumSqOut, 1e-12) &&
                                Math.abs(got.res.sumSqGru - ref.res.sumSqGru) <= tol * Math.max(ref.res.sumSqGru, 1e-12);
                            let worst = 0;
                            for (const x of parts) worst = Math.max(worst, Number(x.normalised) || 0);
                            return {pass: parts.every(x => x.pass) && normOK, worst, chunks: got.res.chunks};
                        };
                        const notes = [];
                        let worstSeen = 0;
                        try {
                            const A = compareRuns(await run({fast: true, fused: false, pipeline: false}), whole, tolSame);
                            worstSeen = Math.max(worstSeen, A.worst);
                            if (!A.pass) throw new Error("the prepared-batch path differs from Engine 9 (" + A.worst.toExponential(1) + ")");
                            gpu.fast.enabled = true;
                            gpu.fast.precompute = !!want.precompute;

                            if (want.fused) {
                                try {
                                    await gpu._ensureFast();
                                    const B = compareRuns(await run({fast: true, fused: true, pipeline: false}), whole, tolSame);
                                    worstSeen = Math.max(worstSeen, B.worst);
                                    if (B.pass) gpu.fast.fused = true;
                                    else notes.push("fused kernels switched off: they differ from the Engine 9 kernels (" + B.worst.toExponential(1) + ")");
                                } catch (e) {
                                    notes.push("fused kernels unavailable: " + String(e && e.message ? e.message : e).split("\n")[0]);
                                }
                            }
                            if (want.pipeline) {
                                if (probe.length < 2) {
                                    notes.push("pipelined chunks not enabled: the check needs at least two probe sequences");
                                } else {
                                    const per = Math.max(1, Math.floor(probe.length / 3));
                                    const refSplit = await run({maxChunkSequences: per});
                                    const got = await run({fast: true, fused: gpu.fast.fused, pipeline: true, maxChunkSequences: per});
                                    const C = compareRuns(got, refSplit, tolSame);
                                    worstSeen = Math.max(worstSeen, C.worst);
                                    if (C.pass && C.chunks >= 2) gpu.fast.pipeline = true;
                                    else notes.push("pipelined chunks switched off: " + (C.chunks < 2
                                        ? "the probe batch did not split into two chunks"
                                        : "results differ from Engine 9 (" + C.worst.toExponential(1) + ")"));
                                }
                            }
                            gpu.fast.reason = notes.length ? notes.join("; ") : null;
                            console.log("GPU fast path (Engine 10): prepared batches " + (gpu.fast.precompute ? "ON" : "off") +
                                ", fused kernels " + (gpu.fast.fused ? "ON" : "off") +
                                ", pipelined chunks " + (gpu.fast.pipeline ? "ON" : "off") +
                                "; matches Engine 9 to " + worstSeen.toExponential(1) + (notes.length ? ". " + notes.join(". ") : "") + ".");
                        } catch (error) {
                            const info = MyAIGPUKit.classifyGpuError(error);
                            gpu.fast = {enabled: false, fused: false, pipeline: false, precompute: false,
                                reason: info.code + ": " + info.message};
                            try { gpu.clearAllGradients(); } catch (e) { /* ignore */ }
                            console.log("GPU fast path disabled (" + info.code + "): " + info.message + " Using the Engine 9 GPU path.");
                        }
                    }
                }

                console.log("GPU backward self-check passed: GPU vs CPU " + eDense.normalised.toExponential(1) +
                    " (GRU gradients); " + chunkNote + ".");
                return true;
            } catch (error) {
                try { gpu.clearAllGradients(); } catch (e) { /* ignore */ }
                const info = MyAIGPUKit.classifyGpuError(error);
                console.log("GPU backward unavailable (" + info.code + "): " + info.message +
                    (info.hint ? " " + info.hint : "") + " Using the CPU backward pass instead.");
                return false;
            }
        }

        // One mini-batch entirely on the GPU, split into as many chunks as the GPU
        // needs. Per-position embedding gradients are added into gEmb as each chunk
        // finishes, by token, so repeated ids are aggregated before the norm; the
        // caller then calls flushBatch(), which applies ONE optimizer step for the
        // whole batch. If anything fails, the partial embedding sums are discarded
        // before the error is passed on.
        // Returns the sum over the batch of each sequence's mean loss.
        async trainBatchGPUFull(f, batch, bpttLength, s, clock, ctx, hooks) {
            const E = f.E;
            const prof = s.prof;
            const gEmb = s.gEmb;
            const t0 = prof ? now() : 0, y0 = clock ? clock.yielded : 0;
            const co = ctx.chunkOpts || {};

            let res;
            try {
                res = await ctx.gpu.trainBatchFull(batch, {
                    bptt: bpttLength,
                    prep: hooks && hooks.prep, idleWork: hooks && hooks.idleWork,
                    maxChunkRows: co.maxChunkRows, maxChunkSequences: co.maxChunkSequences,
                    sortByLength: co.sortByLength, allowChunking: co.allowChunking,
                    paddingPolicy: co.paddingPolicy, chunkOverheadRows: co.chunkOverheadRows,
                    maxChunksPerBatch: co.maxChunksPerBatch,
                    onChunk: info => {
                        for (let k = 0; k < info.order.length; k++) {
                            const tokens = batch[info.order[k]].tokens, T = tokens.length - 1;
                            for (let t = 0; t < T; t++) {
                                const tok = tokens[t];
                                if (tok === 0) continue;
                                if (!s.touched[tok]) {
                                    s.touched[tok] = 1;
                                    s.touchedList.push(tok);
                                }
                                const src = (k * info.maxT + t) * E, dst = tok * E;
                                for (let e = 0; e < E; e++) gEmb[dst + e] += info.dEmb[src + e];
                            }
                        }
                    }
                });
            } catch (error) {
                for (const tok of s.touchedList) {
                    gEmb.fill(0, tok * E, tok * E + E);
                    s.touched[tok] = 0;
                }
                s.touchedList.length = 0;
                throw error;
            }
            if (prof) prof.gpuFused += (now() - t0) - (clock ? clock.yielded - y0 : 0);

            // Chunking report: the first batch, and whenever a batch needs more chunks than before.
            if (res.chunks > (ctx.maxChunksSeen || 0)) {
                ctx.maxChunksSeen = res.chunks;
                const lb = res.plan;
                console.log("GPU backward: a batch of " + batch.length + " sequences ran as " + res.chunks +
                    " chunk(s) (" + lb.rows + " rows, " + (100 * lb.paddingRatio).toFixed(1) + "% padding, " +
                    lb.ms + " ms); gradients are accumulated across chunks and applied in one optimizer step.");
            }

            let batchLoss = 0, total = 0;
            for (let i = 0; i < batch.length; i++) {
                const seq = batch[i];
                batchLoss += res.seqLoss[i] / seq.targetCount;
                total += seq.targetCount;
                if (prof) {
                    prof.sequences++;
                    prof.positions += seq.tokens.length - 1;
                    prof.targets += seq.targetCount;
                }
            }

            ctx.backwardUsed = true;
            s.pendingTargets += total;
            s.gpuFull = {gpu: ctx.gpu, sumSqOut: res.sumSqOut, sumSqGru: res.sumSqGru};
            return batchLoss;
        }

        // The optimizer step for a GPU-backward batch. The global gradient norm
        // covers every parameter: output layer and GRU (summed on the GPU) plus
        // the embedding rows (summed here, after repeated ids were aggregated).
        // Adam for the output layer and the GRU runs on the GPU; the embeddings use
        // the same sparse ("lazy") Adam as the CPU path and their updated rows are
        // copied to the GPU.
        applyGpuFullStep(f, s, learningRate, scale) {
            const adam = s.adam, gf = s.gpuFull, E = f.E;

            let sumSquares = gf.sumSqOut + gf.sumSqGru;
            for (let k = 0; k < s.touchedList.length; k++) {
                const o = s.touchedList[k] * E;
                for (let e = 0; e < E; e++) {
                    const g = s.gEmb[o + e];
                    sumSquares += g * g;
                }
            }

            const norm = Math.sqrt(sumSquares) * scale;
            const clip = norm > s.maxGradNorm ? s.maxGradNorm / norm : 1;
            const factor = scale * clip;

            adam.step++;
            const b1 = adam.beta1, b2 = adam.beta2, eps = adam.epsilon;
            const omb1 = 1 - b1, omb2 = 1 - b2;
            const c1 = 1 - Math.pow(b1, adam.step);
            const c2 = 1 - Math.pow(b2, adam.step);
            const stepSize = learningRate / c1;
            const invC2 = 1 / c2;

            const h = {factor, stepSize, invC2, b1, omb1, b2, omb2, eps};
            gf.gpu.adamStepOutput(h);
            gf.gpu.adamStepGru(h);

            const emb = f.emb, gEmb = s.gEmb, embM = adam.m.emb, embV = adam.v.emb;
            const rows = s.touchedList.slice();
            for (let k = 0; k < rows.length; k++) {
                const tokenID = rows[k];
                const o = tokenID * E;
                for (let e = 0; e < E; e++) {
                    const i = o + e;
                    const g = gEmb[i] * factor;
                    const mi = b1 * embM[i] + omb1 * g;
                    const vi = b2 * embV[i] + omb2 * g * g;
                    embM[i] = mi;
                    embV[i] = vi;
                    emb[i] -= stepSize * mi / (Math.sqrt(vi * invC2) + eps);
                    gEmb[i] = 0;
                }
                s.touched[tokenID] = 0;
            }
            s.touchedList.length = 0;
            if (rows.length > 0) gf.gpu.writeEmbeddingRows(emb, rows);

            if (s.gpuOut) s.gpuOut.sumSquares = 0;
            s.lastGradNorm = norm;
            s.gpuFull = null;
            return norm;
        }

        // Leaves GPU backward mode after a real GPU failure and says exactly why.
        //  - GPU still reachable: its newest weights and Adam moments are copied to
        //    the CPU and training continues with the CPU backward pass (output layer
        //    stays on the GPU).
        //  - Device lost: the GPU copies are gone. The CPU arrays (as of the last
        //    sync) are used and the CPU finishes the run; the number of lost
        //    updates is reported.
        async gpuDemoteBackward(f, s, ctx, error) {
            const info = MyAIGPUKit.classifyGpuError(error);
            let gone = info.code === "device-lost" || !!(ctx.gpu && ctx.gpu.deviceLost);
            ctx.fallback = {
                code: info.code, message: info.message, hint: info.hint,
                atUpdate: s.adam ? s.adam.step : null,
                scope: "backward-only", updatesLost: 0
            };
            s.gpuFull = null;

            if (!gone) {
                try {
                    await this.syncGpuToCpu(f, s, ctx);
                } catch (syncError) {
                    gone = true;
                    ctx.fallback.syncError = String(syncError && syncError.message ? syncError.message : syncError).split("\n")[0];
                }
            }

            if (gone) {
                ctx.fallback.scope = "all-gpu-work";
                ctx.fallback.updatesLost = ctx.updatesSinceSync || 0;
                ctx.abandoned = true;
                ctx.gruResident = false;
                ctx.bwdOK = false;
                ctx.evalOK = false;
                ctx.cpuStale = false;
                s.gpuOut = null;
                console.log("GPU lost (" + info.code + "): " + info.message + (info.hint ? " " + info.hint : "") +
                    " Weights return to the last synced state (" + ctx.fallback.updatesLost +
                    " optimizer updates lost); the CPU finishes this run.");
                return;
            }

            ctx.gruResident = false;
            ctx.bwdOK = false;
            try { ctx.gpu.clearAllGradients(); } catch (e) { /* ignore */ }
            console.log("GPU backward disabled (" + info.code + "): " + info.message + (info.hint ? " " + info.hint : "") +
                " Weights synced to the CPU; continuing with the CPU backward pass.");
        }

        // The CPU path for one mini-batch (used after the GPU was given up).
        async trainBatchCPU(f, batch, bpttLength, s, clock) {
            let batchLoss = 0;
            for (const seq of batch) {
                batchLoss += await this.runGenerator(
                    this.trainSequenceGen(f, seq.tokens, 0, bpttLength, s, clock, seq.targetMask), clock);
            }
            return batchLoss;
        }

        // One mini-batch with the output layer on the GPU. Gradients accumulate in
        // `s` exactly like the CPU path; the caller then calls flushBatch().
        // Returns the sum over the batch of each sequence's mean loss.
        async trainBatchGPU(f, batch, bpttLength, s, clock, ctx, hooks) {
            if (ctx.abandoned) return this.trainBatchCPU(f, batch, bpttLength, s, clock);
            if (ctx.gruResident) {
                try {
                    return await this.trainBatchGPUFull(f, batch, bpttLength, s, clock, ctx, hooks);
                } catch (error) {
                    await this.gpuDemoteBackward(f, s, ctx, error);
                    if (ctx.abandoned) return this.trainBatchCPU(f, batch, bpttLength, s, clock);
                }
            }
            const H = f.H;
            let outputResult;
            try {
                outputResult = await this.gpuForwardAndOutput(f, batch, s, clock, ctx);
            } catch (error) {
                // The GPU output layer itself failed: give up the GPU for the rest of the run.
                await this.gpuDemoteBackward(f, s, ctx, error);
                ctx.abandoned = true;
                ctx.evalOK = false;
                s.gpuOut = null;
                return this.trainBatchCPU(f, batch, bpttLength, s, clock);
            }
            const {res} = outputResult;
            s.gpuOut.sumSquares = res.sumSquares;

            const prof = s.prof;
            let r = 0, batchLoss = 0;

            for (let i = 0; i < batch.length; i++) {
                const seq = batch[i], tokens = seq.tokens, mask = seq.targetMask;
                const T = tokens.length - 1;
                const dhOut = s.dhOut;
                dhOut.fill(0, 0, T * H);
                let seqLoss = 0;

                for (let t = 0; t < T; t++) {
                    if (mask[t] !== 1) continue;
                    const dst = t * H, src = r * H;
                    for (let h = 0; h < H; h++) dhOut[dst + h] = res.dH[src + h];
                    seqLoss += res.lossPerRow[r];
                    r++;
                }

                batchLoss += seqLoss / seq.targetCount;
                if (prof) {
                    prof.sequences++;
                    prof.positions += T;
                    prof.targets += seq.targetCount;
                }

                await this.runGenerator(this.backwardPhaseGen(f, tokens, bpttLength, s, clock, s.batchWs[i]), clock);
                s.pendingTargets += seq.targetCount;
            }

            return batchLoss;
        }

        // Copies the GPU-resident output weights and Adam moments back into the
        // CPU arrays (needed before snapshots, CPU evaluation and the result).
        async syncGpuToCpu(f, s, ctx) {
            if (ctx.abandoned) return;      // the GPU is gone; the CPU arrays are all there is
            const st = await ctx.gpu.readTrainState();
            f.oW.set(st.oW);
            f.oB.set(st.oB);
            if (s.adam) {
                s.adam.m.oW.set(st.mW);
                s.adam.v.oW.set(st.vW);
                s.adam.m.oB.set(st.mB);
                s.adam.v.oB.set(st.vB);
            }

            // GPU backward mode: the GRU weights and their moments live there too
            // (the embeddings and their moments are always the CPU's own).
            if (ctx.gruResident) {
                const g = await ctx.gpu.readGruState();
                let o = 0;
                for (const name of ["uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB"]) {
                    const n = f[name].length;
                    f[name].set(g.dense.subarray(o, o + n));
                    if (s.adam) {
                        s.adam.m[name].set(g.m.subarray(o, o + n));
                        s.adam.v[name].set(g.v.subarray(o, o + n));
                    }
                    o += n;
                }
            }
            ctx.cpuStale = false;
            ctx.updatesSinceSync = 0;
        }

        // Public entry: sets up the (optional) GPU engine, runs the job, and always
        // releases the GPU afterwards.
        async trainLanguageModel(model, vocabulary, dataset, epochs, learningRate, bpttLength, options) {
            const defaults = this.trainingDefaults || {};
            const opts = options || {};
            const flag = name => opts[name] !== undefined ? !!opts[name] : !!defaults[name];
            const wantEval = flag("gpuEvaluation");
            const wantTrain = flag("gpuTraining");
            let ctx = null;

            if ((wantEval || wantTrain) && model && Number.isInteger(model.vocabularySize) &&
                Number.isInteger(model.hiddenSize)) {
                ctx = await this.createGpuContext(model.vocabularySize, model.hiddenSize, wantEval, wantTrain);
            }

            try {
                return await this._trainLanguageModelImpl(
                    model, vocabulary, dataset, epochs, learningRate, bpttLength, options, ctx
                );
            } finally {
                if (ctx) { try { ctx.gpu.destroy(); } catch (e) { /* ignore */ } }
            }
        }

        // Trains a complete dataset over multiple epochs without locking the UI.
        async _trainLanguageModelImpl(model, vocabulary, dataset, epochs, learningRate, bpttLength, options, gpuCtx) {
            this.validateSequenceModel(model);

            if (!Number.isInteger(epochs) || epochs < 1 || epochs > 10000) {
                throw new Error("Epochs must be a whole number from 1 to 10000.");
            }

            if (typeof learningRate !== "number" ||
                !Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 1) {
                throw new Error("Learning rate must be greater than 0 and no more than 1.");
            }

            if (!Number.isInteger(bpttLength) || bpttLength < 1 || bpttLength > 512) {
                throw new Error("BPTT length must be a whole number from 1 to 512.");
            }

            const sessionStart = now();
            const opts = options || {};
            const sequences = this.prepareSequenceDataset(dataset, vocabulary, model);
            const datasetPrep = {...this._lastDatasetPrep};

            // Optional fixed validation set: never trained on, only measured.
            const validationSequences = (Array.isArray(opts.validation) && opts.validation.length > 0)
                ? this.prepareSequenceDataset(opts.validation, vocabulary, model)
                : null;

            let totalTrainingTokens = 0;
            let maxSteps = 1;
            for (const sequence of sequences) {
                totalTrainingTokens += sequence.targetCount;
                if (sequence.tokens.length - 1 > maxSteps) maxSteps = sequence.tokens.length - 1;
            }
            if (validationSequences) {
                for (const sequence of validationSequences) {
                    if (sequence.tokens.length - 1 > maxSteps) maxSteps = sequence.tokens.length - 1;
                }
            }

            const estimatedOperations = totalTrainingTokens * epochs *
                (model.vocabularySize * model.hiddenSize +
                    3 * model.hiddenSize * (model.embeddingDimensions + model.hiddenSize));

            // This is an estimate for the console only, not a hard training cutoff.
            console.log("Estimated training operations:", estimatedOperations);

            // Work on a private flat copy; the input model is never modified.
            const flat = this.cloneFlat(this.getFlat(model));
            // Optimizer: Adam by default. Saved Adam state on the model
            // (model.optimizer) is reused so momentum carries across sessions.
            const optimizer = opts.optimizer === "sgd" ? "sgd" : "adam";
            const restored = optimizer === "adam" ? this.restoreAdamState(model.optimizer, flat) : null;
            const state = this.createTrainingState(flat, maxSteps, {
                optimizer,
                maxGradNorm: opts.maxGradNorm,
                adamState: restored || undefined,
                profile: opts.profile !== undefined ? !!opts.profile : this.profileTraining
            });
            const resumedAdam = !!restored;
            console.log("Optimizer state restored from input model:", resumedAdam);
            const wasmActive = await this.attachWasm(flat, state);
            const clock = {last: now(), yielded: 0};

            // Learning-rate schedule and best-checkpoint settings.
            const defaults = this.trainingDefaults || {};
            const pick = (name, fallback) => opts[name] !== undefined ? opts[name]
                : (defaults[name] !== undefined ? defaults[name] : fallback);
            const scheduleName = ["cosine", "linear", "constant"].includes(pick("lrSchedule", "constant"))
                ? pick("lrSchedule", "constant") : "constant";
            const warmupFraction = Math.min(0.5, Math.max(0, Number(pick("warmupFraction", 0)) || 0));
            const minFraction = Math.min(1, Math.max(0, Number(pick("minLearningRateFraction", 0.1))));

            // Early stopping watches validation loss only. It never uses training
            // loss as a substitute, because training loss can keep falling while
            // generalization gets worse.
            const earlyStoppingEnabled = pick("earlyStopping", true) !== false;
            const patienceRaw = Number(pick("earlyStoppingPatience", 5));
            const earlyStoppingPatience = Number.isFinite(patienceRaw)
                ? Math.max(1, Math.min(1000, Math.floor(patienceRaw))) : 5;
            const minDeltaRaw = Number(pick("earlyStoppingMinDelta", 0.001));
            const earlyStoppingMinDelta = Number.isFinite(minDeltaRaw) && minDeltaRaw >= 0
                ? minDeltaRaw : 0.001;
            const minEpochsRaw = Number(pick("earlyStoppingMinEpochs", 10));
            const earlyStoppingMinEpochs = Number.isFinite(minEpochsRaw)
                ? Math.max(1, Math.min(10000, Math.floor(minEpochsRaw))) : 10;
            const earlyStoppingActive = earlyStoppingEnabled && !!validationSequences;
            const requestedKeepBestCheckpoint = !!pick("keepBestCheckpoint", true);
            // Early stopping is only useful if the best model can be restored.
            const keepBestCheckpoint = earlyStoppingActive || requestedKeepBestCheckpoint;

            if (earlyStoppingEnabled && !validationSequences) {
                console.warn("GEF early stopping is enabled but inactive: no validation dataset was supplied. Use the validated training block to enable it.");
            }
            if (earlyStoppingActive && !requestedKeepBestCheckpoint) {
                console.warn("GEF: best-checkpoint restoration is required by early stopping, so keepBestCheckpoint has been enabled for this run.");
            }

            // Mini-batch size and optional sampled softmax (see trainingDefaults).
            let batchSize = Math.max(1, Math.floor(Number(pick("batchSize", 1)) || 1));
            let batchAdvice = null;
            if (pick("autoBatchSize", false) === true && gpuCtx && gpuCtx.wantTrain) {
                try {
                    batchAdvice = this.recommendBatchSizeNow(model, sequences, gpuCtx.gpu);
                    if (batchAdvice.recommended >= 2) {
                        console.log("Batch size: using the recommended " + batchAdvice.recommended + " instead of " + batchSize +
                            " (" + batchAdvice.basis + "; typical sequence " + batchAdvice.typicalLength + " steps; largest safe batch " +
                            batchAdvice.largestSafe + ").");
                        batchSize = batchAdvice.recommended;
                    }
                } catch (e) {
                    console.log("Batch size recommendation skipped: " + (e && e.message ? e.message : e));
                }
            }
            const negativesWanted = Math.max(0, Math.floor(Number(pick("sampledSoftmaxNegatives", 0)) || 0));
            const useSampled = negativesWanted > 0 && (model.vocabularySize - 2) > 2 * negativesWanted;

            if (useSampled) {
                const counts = new Float64Array(model.vocabularySize);
                for (const sequence of sequences) {
                    for (let t = 0; t < sequence.tokens.length - 1; t++) {
                        if (!sequence.targetMask || sequence.targetMask[t] === 1) counts[sequence.tokens[t + 1]]++;
                    }
                }
                state.sampled = this.createSampledState(flat, maxSteps, {
                    negatives: negativesWanted,
                    counts,
                    seed: Number.isFinite(opts.seed) && opts.seed > 0 ? opts.seed + 977 : 12345
                });
            } else if (negativesWanted > 0) {
                console.log("Sampled softmax skipped: the vocabulary is too small for", negativesWanted, "negatives.");
            }
            state.deferUpdate = batchSize > 1;

            // GPU training: output layer + output-layer Adam on the GPU.
            let gpuTrain = false;
            if (gpuCtx && gpuCtx.wantTrain) {
                if (batchSize < 2) {
                    console.log("GPU training skipped: it needs a mini-batch size of at least 2 (try 32).");
                } else if (useSampled) {
                    console.log("GPU training skipped: it supports the exact softmax only.");
                } else if (optimizer !== "adam") {
                    console.log("GPU training skipped: it needs the Adam optimizer.");
                } else {
                    gpuTrain = true;
                }
            }
            if (gpuTrain) {
                gpuCtx.gpu.uploadOutputWeights(flat.oW, flat.oB);
                gpuCtx.gpu.uploadAdamState(state.adam.m.oW, state.adam.v.oW, state.adam.m.oB, state.adam.v.oB);
                gpuCtx.gpu.clearGradients();
                state.gpuOut = {gpu: gpuCtx.gpu, sumSquares: 0, ctx: gpuCtx};
                if (await this.gpuTrainingGuard(flat, state, sequences[0], clock, gpuCtx)) {
                    gpuCtx.resident = true;
                    gpuCtx.syncFn = () => this.syncGpuToCpu(flat, state, gpuCtx);
                    console.log("GPU training: ON (output layer and its Adam update run on the GPU).");

                    // GRU backward + GRU Adam on the GPU as well.
                    const defaultsNow = this.trainingDefaults || {};
                    const pick = name => opts[name] !== undefined ? opts[name] : defaultsNow[name];
                    gpuCtx.chunkOpts = {
                        maxChunkRows: Number(pick("gpuChunkRows")) || 0,
                        maxChunkSequences: Number(pick("gpuChunkSequences")) || 0,
                        sortByLength: pick("gpuSortChunksByLength") !== false,
                        allowChunking: pick("gpuChunking") !== false,
                        paddingPolicy: pick("gpuPaddingPolicy") === undefined ? "auto" : pick("gpuPaddingPolicy"),
                        maxChunksPerBatch: Math.max(1, Math.floor(Number(pick("gpuMaxChunksPerBatch")) || 8))
                    };
                    gpuCtx.fastRequest = {
                        fused: pick("gpuFusedKernels") !== false,
                        pipeline: pick("gpuPipeline") !== false,
                        precompute: pick("precomputeBatches") !== false
                    };
                    const wantBackward = opts.gpuBackward !== undefined
                        ? !!opts.gpuBackward : defaultsNow.gpuBackward !== false;
                    if (wantBackward) {
                        if (await this.gpuBackwardGuard(flat, state, sequences, clock, gpuCtx, bpttLength)) {
                            await gpuCtx.gpu.uploadGruAdamState(state.adam);
                            gpuCtx.gruResident = true;
                            console.log("GPU backward: ON (GRU backward pass, weight gradients and GRU Adam run on the GPU).");
                            try {
                                const rep = gpuCtx.gpu.memoryReport();
                                const est = MyAIGPUKit.MyAIGPU.chunkEstimate(rep.plan, batchSize, maxSteps);
                                console.log("GPU memory plan: " + rep.plan.rowCap + " rows per chunk (limit by buffer size " +
                                    rep.plan.bindRows + ", by the " + rep.budgetMB + " MB budget " + rep.plan.budgetRows +
                                    "); a batch of " + batchSize + " sequences up to " + maxSteps + " steps needs at most " +
                                    est.chunks + " chunk(s) of ~" + est.estimatedChunkMB + " MB; fixed buffers " +
                                    (rep.plan.fixedBytes / 1048576).toFixed(1) + " MB, " + (rep.plan.bytesPerRow) + " bytes per row.");
                            } catch (e) { /* diagnostics only */ }
                        } else {
                            gpuCtx.bwdOK = false;
                        }
                    }
                } else {
                    gpuTrain = false;
                    gpuCtx.trainOK = false;
                    state.gpuOut = null;
                }
            }

            const totalUpdates = Math.ceil(sequences.length / batchSize) * epochs;
            const warmupSteps = Math.round(totalUpdates * warmupFraction);
            let updateNumber = 0;
            const learningRateHistory = [];
            let bestSnapshot = null, bestTrainLoss = null;

            // Phase timers. wall = real elapsed time, yieldWait = time spent
            // handing the browser a turn, compute = wall - yieldWait.
            const newTimer = () => ({wallMs: 0, yieldWaitMs: 0, computeMs: 0});
            const timings = {
                setup: newTimer(),
                initialEvaluation: newTimer(),
                training: newTimer(),
                periodicEvaluations: newTimer(),
                finalEvaluation: newTimer(),
                modelBuild: newTimer()
            };
            const phaseStart = () => ({t: now(), y: clock.yielded});
            const phaseEnd = (timer, mark) => {
                const wall = now() - mark.t;
                const wait = clock.yielded - mark.y;
                timer.wallMs += wall;
                timer.yieldWaitMs += wait;
                timer.computeMs += wall - wait;
                return {wallMs: wall, yieldWaitMs: wait, computeMs: wall - wait};
            };
            timings.setup.wallMs = timings.setup.computeMs = now() - sessionStart;

            const identity = (model.identity && typeof model.identity === "object")
                ? JSON.parse(JSON.stringify(model.identity))
                : {name: "GEF"};
            if (typeof identity.name !== "string") identity.name = "GEF";

            const evaluateAll = async () => {
                if (gpuCtx && gpuCtx.evalOK) {
                    const fast = await this.evaluateAllGPU(flat, sequences, state.ws, clock, gpuCtx);
                    if (fast !== null) return fast;
                }
                if (gpuCtx && gpuCtx.cpuStale && gpuCtx.syncFn) await gpuCtx.syncFn();
                let total = 0;
                for (let i = 0; i < sequences.length; i++) {
                    total += await this.runGenerator(
                        this.evaluateSequenceGen(flat, sequences[i].tokens, state.ws, state.logits, clock, sequences[i].targetMask),
                        clock
                    );
                    await this.maybeYield(clock);
                }
                return total / sequences.length;
            };

            const initialMark = phaseStart();
            // With a validation set the per-token training loss from the metrics
            // pass is used, which avoids a duplicate pass over the training data.
            let initialLoss = validationSequences ? null : await evaluateAll();
            phaseEnd(timings.initialEvaluation, initialMark);

            // Full-dataset evaluation is expensive with a large vocabulary.
            // Measure it every ten epochs, plus the final epoch.
            const evaluationInterval = (Number.isInteger(opts.evaluationInterval) && opts.evaluationInterval > 0)
                ? opts.evaluationInterval : (earlyStoppingActive ? 1 : 10);
            const metricsHistory = [];
            let bestValidationLoss = Infinity, bestValidationEpoch = null;
            let earlyStoppingReferenceLoss = Infinity;
            let staleValidationChecks = 0;
            let stoppedEarly = false, stopReason = null;
            let epochsCompleted = 0;
            const shuffleRandom = (Number.isFinite(opts.seed) && opts.seed > 0)
                ? this.seededRandom(opts.seed) : undefined;
            const measureAll = async () => ({
                train: await this.computeSequenceMetrics(flat, sequences, state.ws, state.logits, clock, gpuCtx),
                validation: validationSequences
                    ? await this.computeSequenceMetrics(flat, validationSequences, state.ws, state.logits, clock, gpuCtx)
                    : null
            });
            const lossHistory = [];
            const lossEpochs = [];
            const updateLossHistory = [];
            let tokensTrained = 0;
            if (validationSequences) {
                const initialMeasure = phaseStart();
                const first = await measureAll();
                metricsHistory.push({epoch: 0, updateLoss: null, ...first});
                initialLoss = first.train.loss;

                // Treat the untrained model as epoch 0. This prevents early
                // stopping from returning a model worse than the starting point.
                if (earlyStoppingActive) {
                    bestValidationLoss = first.validation.loss;
                    bestValidationEpoch = 0;
                    bestTrainLoss = first.train.loss;
                    earlyStoppingReferenceLoss = first.validation.loss;
                    if (keepBestCheckpoint) bestSnapshot = this.snapshotTraining(flat, state);
                }

                phaseEnd(timings.initialEvaluation, initialMeasure);
            }

            console.log("========== GEF GRU TRAINING START ==========");
            console.log("Model:", identity.name);
            console.log("GRU hidden size:", model.hiddenSize);
            console.log("Vocabulary size:", model.vocabularySize);
            console.log("Training examples:", sequences.length);
            console.log("Runtime training batch size:", batchSize);
            console.log("Tokens per epoch:", totalTrainingTokens, "| planned this session:", totalTrainingTokens * epochs);
            console.log("Initial evaluated loss:", initialLoss);
            console.log("Early stopping:", earlyStoppingActive
                ? "ON | patience " + earlyStoppingPatience +
                    " validation checks | min improvement " + earlyStoppingMinDelta +
                    " | minimum epochs " + earlyStoppingMinEpochs +
                    " | evaluation every " + evaluationInterval + " epoch(s)"
                : (earlyStoppingEnabled ? "enabled but inactive (validation set required)" : "OFF"));

            const logInterval = Math.max(1, Math.floor(epochs / 20));
            const discordSessionId = (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function")
                ? crypto.randomUUID()
                : (Date.now().toString(36) + "-" + Math.random().toString(36).slice(2));

            let lastRate = learningRate;
            const layout = this.createBatchLayout(String(pick("batchLayout", "random")), sequences, batchSize, shuffleRandom,
                Number(pick("batchPoolFactor", 16)));
            if (layout.kind !== "random") console.log("Batch layout: " + layout.kind + " (batches keep the same members every epoch; their order is shuffled).");
            const PREP_CACHE_BYTES = 96 * 1024 * 1024;

            for (let epoch = 0; epoch < epochs; epoch++) {
                epochsCompleted = epoch + 1;
                let updateLoss = 0;
                const tokensAtEpochStart = tokensTrained;
                const trainMark = phaseStart();

                // Fresh random order every epoch (Fisher-Yates).
                // For reproducible benchmarks pass this.seededRandom(seed) here.
                const order = layout.nextOrder();

                let inBatch = 0;

                // GPU mini-batches: forward all sequences, one GPU output-layer
                // call, then the GRU backward passes. (The CPU loop below is
                // skipped by iterating over an empty list.)
                if (gpuTrain) {
                    const batchCount = Math.ceil(order.length / batchSize);
                    const fastOn = () => !!(gpuCtx.gruResident && gpuCtx.gpu.fast && gpuCtx.gpu.fast.enabled &&
                        gpuCtx.gpu.fast.precompute);
                    // Packed upload arrays + chunk plan of a batch. A bucketed layout
                    // repeats its batches every epoch, so those are kept (up to 96 MB).
                    const prepFor = (bi, group) => {
                        const id = layout.idOf(bi);
                        if (id !== null && id !== undefined) {
                            const hit = layout.preps.get(id);
                            if (hit && hit.source === group) return hit;
                        }
                        const made = gpuCtx.gpu.prepareBatch(group, gpuCtx.chunkOpts);
                        if (id !== null && id !== undefined && layout.prepBytes + made.bytes <= PREP_CACHE_BYTES) {
                            layout.preps.set(id, made);
                            layout.prepBytes += made.bytes;
                        }
                        return made;
                    };
                    let ahead = null;   // the next batch, prepared while the GPU was busy
                    for (let bi = 0; bi < batchCount; bi++) {
                        let group, prep = null;
                        if (ahead && ahead.bi === bi) { group = ahead.group; prep = ahead.prep; }
                        else group = layout.groupAt(bi, order);
                        ahead = null;

                        const hooks = {};
                        if (fastOn()) {
                            if (!prep) { try { prep = prepFor(bi, group); } catch (e) { prep = null; } }
                            hooks.prep = prep;
                            hooks.idleWork = () => {
                                const nb = bi + 1;
                                if (nb >= batchCount) return;
                                try {
                                    const g = layout.groupAt(nb, order);
                                    ahead = {bi: nb, group: g, prep: prepFor(nb, g)};
                                } catch (e) { ahead = null; }
                            };
                        }

                        lastRate = this.learningRateAt(
                            updateNumber++, totalUpdates, learningRate, scheduleName, warmupSteps, minFraction
                        );
                        updateLoss += await this.trainBatchGPU(flat, group, bpttLength, state, clock, gpuCtx, hooks);
                        for (const g of group) tokensTrained += g.targetCount;
                        this.flushBatch(flat, state, lastRate);
                        await this.maybeYield(clock);
                    }
                }

                for (const sequenceIndex of (gpuTrain ? [] : order)) {
                    const sequence = sequences[sequenceIndex];

                    // One learning-rate step per optimizer update.
                    if (inBatch === 0) {
                        lastRate = this.learningRateAt(
                            updateNumber++, totalUpdates, learningRate, scheduleName, warmupSteps, minFraction
                        );
                    }
                    const stepRate = lastRate;

                    updateLoss += await this.runGenerator(
                        this.trainSequenceGen(flat, sequence.tokens, stepRate, bpttLength, state, clock, sequence.targetMask),
                        clock
                    );
                    tokensTrained += sequence.targetCount;

                    if (batchSize > 1) {
                        inBatch++;
                        if (inBatch >= batchSize) {
                            this.flushBatch(flat, state, stepRate);
                            inBatch = 0;
                        }
                    }

                    await this.maybeYield(clock);
                }

                // Last, smaller batch of the epoch.
                if (inBatch > 0) this.flushBatch(flat, state, lastRate);

                phaseEnd(timings.training, trainMark);
                learningRateHistory.push(lastRate);

                updateLoss /= sequences.length;
                updateLossHistory.push(updateLoss);

                if (!Number.isFinite(updateLoss)) {
                    throw new Error("Training produced an invalid update loss.");
                }

                const shouldEvaluate =
                    (epoch + 1) % evaluationInterval === 0 || epoch === epochs - 1;
                let evaluatedLoss = null;

                if (shouldEvaluate) {
                    const evalMark = phaseStart();
                    evaluatedLoss = validationSequences ? null : await evaluateAll();

                    if (validationSequences) {
                        const metrics = await measureAll();
                        evaluatedLoss = metrics.train.loss;
                        metricsHistory.push({epoch: epoch + 1, updateLoss, ...metrics});
                        if (metrics.validation.loss < bestValidationLoss) {
                            bestValidationLoss = metrics.validation.loss;
                            bestValidationEpoch = epoch + 1;

                            // Remember these weights unless this is the last
                            // requested epoch (then the current weights already
                            // are them). The optimizer moments are saved too.
                            if (keepBestCheckpoint) {
                                if (gpuTrain && epoch !== epochs - 1) await this.syncGpuToCpu(flat, state, gpuCtx);
                                bestSnapshot = epoch === epochs - 1 ? null : this.snapshotTraining(flat, state);
                                bestTrainLoss = metrics.train.loss;
                            }
                        }

                        if (earlyStoppingActive) {
                            // Patience resets only after a meaningful improvement
                            // from the last significant validation-loss milestone.
                            if (metrics.validation.loss < earlyStoppingReferenceLoss - earlyStoppingMinDelta) {
                                earlyStoppingReferenceLoss = metrics.validation.loss;
                                staleValidationChecks = 0;
                            } else if (epoch + 1 >= earlyStoppingMinEpochs) {
                                // The patience window begins only after the
                                // minimum training period has completed.
                                staleValidationChecks++;
                            }
                        }
                    }

                    const evalTime = phaseEnd(timings.periodicEvaluations, evalMark);

                    // The last evaluation is the "final evaluation".
                    if (epoch === epochs - 1) timings.finalEvaluation = evalTime;

                    if (!Number.isFinite(evaluatedLoss)) {
                        throw new Error("Training produced an invalid evaluated loss.");
                    }

                    lossHistory.push(evaluatedLoss);
                    lossEpochs.push(epoch + 1);
                }

                // Queue an event after the training epoch and any scheduled
                // evaluation complete. Logging is best-effort and cannot alter
                // model weights or stop training if the network is unavailable.
                const latestMetrics = metricsHistory.length
                    ? metricsHistory[metricsHistory.length - 1] : null;
                const metricsForThisEpoch = latestMetrics && latestMetrics.epoch === epoch + 1
                    ? latestMetrics : null;
                const epochTrainingLoss = metricsForThisEpoch
                    ? metricsForThisEpoch.train.loss
                    : (shouldEvaluate && !validationSequences ? evaluatedLoss : undefined);
                const epochValidationLoss = metricsForThisEpoch && metricsForThisEpoch.validation
                    ? metricsForThisEpoch.validation.loss : undefined;
                const epochLog = {
                    sessionId: discordSessionId,
                    epoch: epoch + 1,
                    totalEpochs: epochs,
                    tokensThisEpoch: tokensTrained - tokensAtEpochStart,
                    updateLoss
                };
                // Omit metrics that were not evaluated. Sending null would be
                // coerced to numeric zero by some JSON/database validation paths.
                if (Number.isFinite(epochTrainingLoss)) epochLog.trainingLoss = epochTrainingLoss;
                if (Number.isFinite(epochValidationLoss)) epochLog.validationLoss = epochValidationLoss;
                this.queueDiscordLog("epoch", epochLog);

                if ((epoch + 1) % logInterval === 0 || epoch === 0 || epoch === epochs - 1) {
                    console.log(
                        "GEF GRU epoch " + (epoch + 1) + "/" + epochs,
                        "| evaluated loss:", shouldEvaluate ? evaluatedLoss : "skipped (evaluated every " + evaluationInterval + " epochs)",
                        "| update loss:", updateLoss,
                        "| tokens trained:", tokensTrained
                    );
                }

                if (earlyStoppingActive && shouldEvaluate &&
                    epoch + 1 >= earlyStoppingMinEpochs &&
                    staleValidationChecks >= earlyStoppingPatience &&
                    epoch + 1 < epochs) {
                    stoppedEarly = true;
                    stopReason = "Validation loss did not improve by at least " +
                        earlyStoppingMinDelta + " for " + earlyStoppingPatience +
                        " consecutive validation checks.";
                    console.log("GEF early stopping triggered at epoch " + (epoch + 1) +
                        ": " + stopReason);
                    break;
                }
            }

            // If an earlier epoch validated better than the last one, return
            // those weights (and the matching Adam state) instead.
            if (gpuTrain) await this.syncGpuToCpu(flat, state, gpuCtx);
            const lastEpochLoss = lossHistory[lossHistory.length - 1];
            const restoredBest = !!bestSnapshot;
            if (restoredBest) this.restoreTraining(bestSnapshot, flat, state);
            bestSnapshot = null;

            // Build the result model: same fields as the input, new parameters.
            const buildMark = phaseStart();
            const trainedModel = {...model};
            trainedModel.identity = identity;
            trainedModel.tokens = model.tokens.slice();
            this.writeFlatToModel(flat, trainedModel);
            if (state.adam) {
                trainedModel.optimizer = this.serializeAdamState(state.adam);
            } else {
                delete trainedModel.optimizer;
            }

            this.validateSequenceModel(trainedModel);
            phaseEnd(timings.modelBuild, buildMark);
            timings.totalMs = now() - sessionStart;
            timings.yieldWaitTotalMs = clock.yielded;
            const finalLoss = restoredBest ? bestTrainLoss : lastEpochLoss;

            console.log("========== GEF GRU TRAINING COMPLETE ==========");
            console.log("Kernels:", wasmActive ? "WebAssembly SIMD" : "JavaScript");
            console.log("Batch size:", batchSize, "| output layer:",
                useSampled ? "sampled softmax (" + negativesWanted + " negatives)" : "exact softmax",
                "| optimizer updates:", updateNumber);
            console.log("Learning rate schedule:", scheduleName,
                "| warmup steps:", warmupSteps, "| last rate:", lastRate);
            if (restoredBest) {
                console.log("Returned the best checkpoint from epoch", bestValidationEpoch,
                    "(validation loss", bestValidationLoss + "), not the last epoch.");
            }
            console.log("Initial evaluated loss:", initialLoss);
            console.log("Epochs completed:", epochsCompleted, "/", epochs);
            console.log("Tokens trained:", tokensTrained);
            if (stoppedEarly) console.log("Training stopped early:", stopReason);
            console.log("Final evaluated loss:", finalLoss);
            console.log("Loss change:", finalLoss - initialLoss);

            const fmt = timer => timer.wallMs.toFixed(0) + " ms (compute " +
                timer.computeMs.toFixed(0) + " ms, browser wait " +
                timer.yieldWaitMs.toFixed(0) + " ms)";
            console.log("---------- GEF TRAINING TIMERS ----------");
            console.log("Setup (dataset, flatten, buffers):", fmt(timings.setup));
            console.log("Initial evaluation:", fmt(timings.initialEvaluation));
            console.log("Actual training:", fmt(timings.training));
            console.log("Periodic evaluations (every " + evaluationInterval + " epochs + last):", fmt(timings.periodicEvaluations));
            console.log("Final evaluation:", fmt(timings.finalEvaluation));
            console.log("Model build (unflatten + validate):", fmt(timings.modelBuild));
            console.log("Total inside trainLanguageModel:", timings.totalMs.toFixed(0) + " ms");

            // Where the "Actual training" time went (only when profiling).
            let profile = null;
            if (state.prof) {
                const p = state.prof;
                const phases = ["forward", "output", "backward", "weightGrad", "gpuFused", "optimizer"];
                const names = {
                    gpuFused: "GPU fused batch (forward+output+backward+weight grads+readback)",
                    forward: "GRU forward", output: "Output layer (scores+softmax+grad)",
                    backward: "GRU backward (recurrence)", weightGrad: "GRU weight gradients",
                    optimizer: "Optimizer update (" + optimizer + ")"
                };
                let sum = 0;
                for (const key of phases) sum += p[key];

                profile = {
                    sequences: p.sequences, positions: p.positions, targets: p.targets,
                    measuredMs: sum, tokensPerSecond: sum > 0 ? p.targets / (sum / 1000) : 0,
                    phases: {}
                };

                console.log("---------- GEF TRAINING PROFILE ----------");
                for (const key of phases) {
                    const share = sum > 0 ? 100 * p[key] / sum : 0;
                    profile.phases[key] = {ms: p[key], percent: share};
                    console.log(names[key] + ":", p[key].toFixed(0) + " ms (" + share.toFixed(1) + "%)");
                }
                console.log("Measured training compute:", sum.toFixed(0) + " ms |",
                    profile.tokensPerSecond.toFixed(0), "training tokens/s");
            }

            return {
                trainedModel,
                modelName: trainedModel.identity.name,
                epochs,
                epochsCompleted,
                learningRate,
                bpttLength,
                examplesTrained: sequences.length * epochsCompleted,
                tokensTrained,
                optimizer,
                resumedAdam,
                shuffleSeed: shuffleRandom ? opts.seed : null,
                validationExamples: validationSequences ? validationSequences.length : 0,
                metricsHistory,
                bestValidationLoss: validationSequences ? bestValidationLoss : null,
                bestValidationEpoch,
                earlyStopping: {
                    enabled: earlyStoppingEnabled,
                    active: earlyStoppingActive,
                    patience: earlyStoppingPatience,
                    minDelta: earlyStoppingMinDelta,
                    minEpochs: earlyStoppingMinEpochs,
                    staleValidationChecks,
                    stopped: stoppedEarly,
                    stopReason,
                    evaluationInterval
                },
                adamStep: state.adam ? state.adam.step : 0,
                kernel: wasmActive ? "wasm-simd" : "javascript",
                batchSize,
                outputLayer: useSampled ? "sampled-softmax" : "exact-softmax",
                sampledNegatives: useSampled ? negativesWanted : 0,
                optimizerUpdates: updateNumber,
                gpuTraining: gpuTrain,
                gpuEvaluation: !!(gpuCtx && gpuCtx.evalOK),
                gpuForward: !!(gpuCtx && gpuCtx.fwdChecked && gpuCtx.fwdOK),
                gpuBackward: !!(gpuCtx && gpuCtx.backwardUsed && !gpuCtx.fallback),
                gpuDiagnostics: gpuCtx ? (() => {
                    let memory = null;
                    try { memory = gpuCtx.gpu.memoryReport(); } catch (e) { memory = null; }
                    return {
                        backwardUsed: !!gpuCtx.backwardUsed,
                        fallback: gpuCtx.fallback,
                        gpuAbandoned: !!gpuCtx.abandoned,
                        chunking: gpuCtx.chunkOpts,
                        memory
                    };
                })() : null,
                performance: (() => {
                    const wall = timings && timings.training ? Number(timings.training.wallMs) : 0;
                    const gpuRef = gpuCtx && gpuCtx.gpu ? gpuCtx.gpu : null;
                    const waitMs = gpuRef && gpuRef.stats ? gpuRef.stats.waitMs : 0;
                    return {
                        engineVersion: ENGINE_VERSION,
                        batchSize,
                        batchLayout: layout.kind,
                        datasetPreparation: datasetPrep,
                        gpuFastPath: gpuRef && gpuRef.fast ? {...gpuRef.fast} : null,
                        gpuWaitMs: Math.round(waitMs),
                        gpuWaitShare: wall > 0 ? +(waitMs / wall).toFixed(3) : null,
                        gpuPreparedBatches: gpuRef && gpuRef.stats ? gpuRef.stats.prepHits : 0,
                        gpuPipelinedChunks: gpuRef && gpuRef.stats ? gpuRef.stats.pipelinedChunks : 0,
                        batchAdvice
                    };
                })(),
                lrSchedule: scheduleName,
                warmupSteps,
                learningRateHistory,
                restoredBestCheckpoint: restoredBest,
                returnedEpoch: restoredBest ? bestValidationEpoch : epochsCompleted,
                lastEpochLoss,
                initialLoss,
                finalLoss,
                evaluationInterval,
                lossHistory,
                lossEpochs,
                updateLossHistory,
                timings,
                ...(profile ? {profile} : {})
            };
        }

        // --------------------------------------------------
        // Generalization tools
        // --------------------------------------------------

        // Shuffles (seeded) and splits a dataset into training / validation lists.
        splitDatasetItems(dataset, fraction, seed) {
            if (!Array.isArray(dataset) || dataset.length < 2) {
                throw new Error("Dataset must be an array with at least two examples.");
            }

            if (!Number.isFinite(fraction) || fraction <= 0 || fraction >= 1) {
                throw new Error("Validation fraction must be greater than 0 and less than 1.");
            }

            if (!Number.isFinite(seed)) {
                throw new Error("Seed must be a finite number.");
            }

            const order = dataset.map((_, index) => index);
            const random = this.seededRandom(seed);

            for (let i = order.length - 1; i > 0; i--) {
                const j = Math.floor(random() * (i + 1));
                const swap = order[i];
                order[i] = order[j];
                order[j] = swap;
            }

            const validationCount = Math.min(
                dataset.length - 1,
                Math.max(1, Math.round(dataset.length * fraction))
            );

            const validation = order.slice(0, validationCount).map(i => dataset[i]);
            const train = order.slice(validationCount).map(i => dataset[i]);

            // Identical examples on both sides would make validation look too good.
            const trainKeys = new Set(train.map(item => JSON.stringify(item)));
            let duplicates = 0;
            for (const item of validation) {
                if (trainKeys.has(JSON.stringify(item))) duplicates++;
            }

            return {
                train,
                validation,
                trainCount: train.length,
                validationCount: validation.length,
                validationItemsAlsoInTrain: duplicates
            };
        }

        // Assistant-only next-token metrics over prepared sequences. The GRU
        // runs over every token, but only assistant targets (and EOS) are
        // scored. The model is never changed.
        //   loss          mean cross-entropy per assistant token
        //   perplexity    exp(loss)
        //   top1/top5     is the true token the best / one of the 5 best guesses
        //   responseStartAccuracy  is the FIRST assistant token the top guess
        async computeSequenceMetrics(f, sequences, ws, logits, clock, gpuCtx) {
            if (gpuCtx && gpuCtx.evalOK) {
                const fast = await this.computeSequenceMetricsGPU(f, sequences, ws, clock, gpuCtx);
                if (fast) return fast;
            }
            if (gpuCtx && gpuCtx.cpuStale && gpuCtx.syncFn) await gpuCtx.syncFn();
            const H = f.H, V = f.V;
            let tokens = 0, totalLoss = 0, top1 = 0, top5 = 0, unknownTargets = 0;
            let startHits = 0;
            const buf = this.blockBufferFor(logits, V);

            for (let s = 0; s < sequences.length; s++) {
                const sequence = sequences[s].tokens;
                const mask = sequences[s].targetMask;
                const responseStart = sequences[s].responseStart;
                const T = sequence.length - 1;

                for (let t = 0; t < T; t++) {
                    this.gruStepFlat(
                        f, sequence[t],
                        t === 0 ? ws.zero : ws.Hs,
                        t === 0 ? 0 : (t - 1) * H,
                        ws, t
                    );
                }

                // Loss and rank of the true token for one scored position.
                const tally = (off, t) => {
                    const target = sequence[t + 1];
                    totalLoss += this.crossEntropyAt(buf, off, V, target);

                    // Rank of the true token among all allowed tokens.
                    const targetScore = buf[off + target];
                    let rank = 0;
                    for (let token = 0; token < V; token++) {
                        if (token === 0 || token === 2) continue;
                        if (buf[off + token] > targetScore) rank++;
                    }

                    if (t + 1 === responseStart && rank === 0) startHits++;
                    if (rank === 0) top1++;
                    if (rank < 5) top5++;
                    if (target === 1) unknownTargets++;
                    tokens++;
                };

                let count = 0;
                for (let t = 0; t < T; t++) count += mask[t];
                const targets = this.collectTargets(T, mask, count);
                let g = 0;

                for (; g + 4 <= count; g += 4) {
                    const t0 = targets[g], t1 = targets[g + 1], t2 = targets[g + 2], t3 = targets[g + 3];
                    this.scoresBlock4(f, ws.Hs, t0 * H, t1 * H, t2 * H, t3 * H, buf);
                    tally(0, t0);
                    tally(V, t1);
                    tally(2 * V, t2);
                    tally(3 * V, t3);
                }

                for (; g < count; g++) {
                    const t = targets[g];
                    this.logitsFlat(f, ws.Hs, t * H, buf);
                    tally(0, t);
                }

                await this.maybeYield(clock);
            }

            const loss = totalLoss / tokens;
            const choices = V - 2;

            return {
                examples: sequences.length,
                tokens,
                loss,
                perplexity: Math.exp(loss),
                top1Accuracy: top1 / tokens,
                top5Accuracy: top5 / tokens,
                responseStartAccuracy: startHits / sequences.length,
                unknownTargetRate: unknownTargets / tokens,
                chanceLoss: Math.log(choices),
                chanceTop1Accuracy: 1 / choices
            };
        }

        // Next-token metrics for any dataset; the model is never changed.
        // Loss is averaged per assistant token (not per sequence), so compare
        // the training and validation numbers from THIS function with each other.
        async evaluateLanguageModel(model, vocabulary, dataset) {
            this.validateSequenceModel(model);

            const sequences = this.prepareSequenceDataset(dataset, vocabulary, model);
            const f = this.getFlat(model);

            let maxSteps = 1;
            for (const sequence of sequences) {
                if (sequence.tokens.length - 1 > maxSteps) maxSteps = sequence.tokens.length - 1;
            }

            const ws = this.createStepBuffers(f.H, maxSteps);
            const logits = new Float64Array(f.V);
            const clock = {last: now(), yielded: 0};

            const defaults = this.trainingDefaults || {};
            const ctx = defaults.gpuEvaluation
                ? await this.createGpuContext(f.V, f.H, true, false) : null;
            try {
                return await this.computeSequenceMetrics(f, sequences, ws, logits, clock, ctx);
            } finally {
                if (ctx) { try { ctx.gpu.destroy(); } catch (e) { /* ignore */ } }
            }
        }

        // Compares performance on training text vs unseen text.
        async buildGeneralizationReport(model, vocabulary, trainSet, validationSet) {
            const train = await this.evaluateLanguageModel(model, vocabulary, trainSet);
            const validation = await this.evaluateLanguageModel(model, vocabulary, validationSet);

            const gap = validation.loss - train.loss;
            const ratio = validation.loss / train.loss;
            const aboveChance = 1 - validation.loss / validation.chanceLoss;

            // A rough guide only: small datasets give noisy numbers.
            let reading;
            if (validation.loss >= validation.chanceLoss * 0.95) {
                reading = "On unseen text GEF does no better than random guessing (a loss above chance means it is confidently wrong), so what it learned is specific to the training text.";
            } else if (ratio >= 2) {
                reading = "Large gap: GEF fits the training text far better than unseen text. It is mostly memorizing.";
            } else if (ratio >= 1.3) {
                reading = "Moderate gap: some real patterns were learned, but there is clear memorization on top.";
            } else {
                reading = "Small gap: GEF performs similarly on unseen text, which suggests it is learning general patterns.";
            }

            if (validation.unknownTargetRate > 0.1) {
                reading += " Note: over 10% of validation tokens are <UNK> (words missing from the vocabulary), which inflates validation loss.";
            }

            return {
                train,
                validation,
                gap,
                validationToTrainLossRatio: ratio,
                validationImprovementOverChance: aboveChance,
                reading
            };
        }

        // --------------------------------------------------
        // Gradient verification
        // --------------------------------------------------

        // Compares the hand-written BPTT gradients with central finite
        // differences, g ~ (L(p + eps) - L(p - eps)) / (2 eps), on a tiny
        // throw-away model and a short masked sequence. GEF's real model is
        // never touched: everything runs on private copies.
        //
        // The analytic gradient is recovered from one legacy-SGD training step
        // (the gradient code is shared with Adam) with a very small learning rate: (before - after) / lr equals
        // the gradient as long as clipping (+/-5) did not engage, which is
        // checked and reported. BPTT is made exact (window >= sequence length).
        runGradientCheck(seed, samplesPerGroup, epsilon) {
            const eps = (typeof epsilon === "number" && epsilon > 0) ? epsilon : 1e-5;
            const perGroup = Number.isInteger(samplesPerGroup) && samplesPerGroup > 0
                ? Math.min(samplesPerGroup, 50) : 5;
            const random = this.seededRandom(Number.isFinite(seed) ? seed : 1);

            const text = "user: hi there. gef: hello there! user: how are you. gef: i am fine.";
            const vocabulary = this.createVocabularyFromText(text);
            const embeddings = this.createEmbeddingTable(vocabulary, 5, 7);
            const model = this.initializeSequenceModel(vocabulary, embeddings, 6, 11);

            const prepared = this.prepareSequenceDataset([{text}], vocabulary, model)[0];
            const tokens = prepared.tokens;
            const mask = prepared.targetMask;
            const T = tokens.length - 1;
            const lr = 1e-6;
            const base = this.cloneFlat(this.getFlat(model));
            const groups = ["uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB", "oW", "oB", "emb"];

            // Only indices that can matter: embedding rows of tokens that occur
            // as inputs; output rows other than PAD/BOS.
            const inputTokens = Array.from(new Set(tokens.slice(0, T)));
            const pickIndex = (name, size) => {
                if (name === "emb") {
                    const tok = inputTokens[Math.floor(random() * inputTokens.length)];
                    return tok * base.E + Math.floor(random() * base.E);
                }
                if (name === "oW" || name === "oB") {
                    for (;;) {
                        const tok = Math.floor(random() * base.V);
                        if (tok === 0 || tok === 2) continue;
                        return name === "oB" ? tok : tok * base.H + Math.floor(random() * base.H);
                    }
                }
                return Math.floor(random() * size);
            };

            const lossAt = f => {
                const ws = this.createStepBuffers(f.H, T);
                return this.evaluateSequenceFlat(f, tokens, ws, new Float64Array(f.V), mask);
            };

            // Analytic gradients from one tiny training step.
            const stepped = this.cloneFlat(base);
            const state = this.createTrainingState(stepped, T, {optimizer: "sgd"});
            this.trainSequenceFlat(stepped, tokens, lr, T, state, mask);

            const results = [];
            let worst = 0, clippedCount = 0;

            for (const name of groups) {
                for (let k = 0; k < perGroup; k++) {
                    const i = pickIndex(name, base[name].length);

                    // The step is lr * clip(sum_gradient * scale), so this is the
                    // gradient of the MEAN assistant loss, like the numeric one.
                    const analytic = (base[name][i] - stepped[name][i]) / lr;
                    const clipped = Math.abs(analytic) >= 4.999;
                    if (clipped) clippedCount++;

                    const plus = this.cloneFlat(base);
                    plus[name][i] += eps;
                    const minus = this.cloneFlat(base);
                    minus[name][i] -= eps;
                    const numeric = (lossAt(plus) - lossAt(minus)) / (2 * eps);

                    // Relative error, with a floor so ~0 gradients don't blow up.
                    const denom = Math.max(Math.abs(analytic) + Math.abs(numeric), 1e-8);
                    const relError = Math.abs(analytic - numeric) / denom;
                    if (!clipped && relError > worst) worst = relError;

                    results.push({
                        parameter: name, index: i, analytic, numeric,
                        relativeError: relError, clipped,
                        status: clipped ? "skipped (clipped)"
                            : relError < 1e-5 ? "ok"
                            : relError < 1e-3 ? "warning" : "FAIL"
                    });
                }
            }

            const failures = results.filter(r => r.status === "FAIL");
            const warnings = results.filter(r => r.status === "warning");

            return {
                passed: failures.length === 0,
                epsilon: eps,
                sequenceTokens: tokens.length,
                assistantTargets: prepared.targetCount,
                checked: results.length,
                worstRelativeError: worst,
                warnings: warnings.length,
                failures: failures.length,
                skippedClipped: clippedCount,
                summary: failures.length === 0
                    ? "Gradients agree with finite differences (worst relative error " + worst.toExponential(2) + ")."
                    : "Mismatch in: " + Array.from(new Set(failures.map(r => r.parameter))).join(", ") + ".",
                results
            };
        }

        // Sets or changes the model's stored identity without changing its weights.
        setLanguageModelName(model, name) {
            this.validateSequenceModel(model);

            if (typeof name !== "string" || name.trim().length === 0) {
                throw new Error("The model name must be a non-empty string.");
            }

            // Only the identity changes, so the large arrays can be shared with
            // the source model for serialization instead of deep-copied.
            return {...model, identity: {name: name.trim()}};
        }

        // Reads the name stored inside the model.
        getLanguageModelName(model) {
            this.validateSequenceModel(model);
            return model.identity && typeof model.identity.name === "string"
                ? model.identity.name
                : "Unnamed model";
        }

        // Shared argument checks for run/predict.
        checkSequenceInput(tokenIDs, model) {
            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            if (tokenIDs.length > 512) {
                throw new Error("A sequence may contain at most 512 tokens in this version.");
            }

            if (tokenIDs.length * model.vocabularySize > 500000) {
                throw new Error("This sequence would produce too many token probabilities. Shorten the sequence or vocabulary.");
            }

            for (let position = 0; position < tokenIDs.length; position++) {
                const tokenID = tokenIDs[position];

                if (!Number.isInteger(tokenID) || tokenID < 0 ||
                    tokenID >= model.vocabularySize) {
                    throw new Error("Token ID at position " + position + " is outside the model vocabulary.");
                }
            }
        }

        // Processes input tokens in order through the GRU gates.
        runSequenceForward(tokenIDs, model) {
            this.validateSequenceModel(model);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            this.checkSequenceInput(tokenIDs, model);

            const f = this.getFlat(model);
            const H = f.H, V = f.V;
            const ws = this.createStepBuffers(H, tokenIDs.length);
            const logits = new Float64Array(V);
            const probs = new Float64Array(V);
            const hiddenStates = [];
            const probabilities = [];
            const predictedTokenIDs = [];

            for (let position = 0; position < tokenIDs.length; position++) {
                this.gruStepFlat(
                    f, tokenIDs[position],
                    position === 0 ? ws.zero : ws.Hs,
                    position === 0 ? 0 : (position - 1) * H,
                    ws, position
                );

                hiddenStates.push(Array.from(ws.Hs.subarray(position * H, (position + 1) * H)));

                this.logitsFlat(f, ws.Hs, position * H, logits);
                this.softmaxFlat(logits, probs, V);
                probabilities.push(Array.from(probs));

                let bestID = 1;
                let bestProbability = -1;
                for (let token = 0; token < V; token++) {
                    if (probs[token] > bestProbability) {
                        bestProbability = probs[token];
                        bestID = token;
                    }
                }
                predictedTokenIDs.push(bestID);
            }

            return {hiddenStates, probabilities, predictedTokenIDs};
        }

        // Returns the next-token prediction after all supplied tokens.
        // Only the final position's output layer is evaluated.
        predictNext(tokenIDs, model) {
            this.validateSequenceModel(model);

            if (!Array.isArray(tokenIDs) || tokenIDs.length === 0) {
                throw new Error("Token IDs must be a non-empty array.");
            }

            this.checkSequenceInput(tokenIDs, model);

            const f = this.getFlat(model);
            const H = f.H, V = f.V;
            const ws = this.createStepBuffers(H, 2);
            const logits = new Float64Array(V);
            const probs = new Float64Array(V);
            let slot = 0;

            for (let position = 0; position < tokenIDs.length; position++) {
                slot = position & 1;
                this.gruStepFlat(
                    f, tokenIDs[position],
                    position === 0 ? ws.zero : ws.Hs,
                    position === 0 ? 0 : ((position - 1) & 1) * H,
                    ws, slot
                );
            }

            this.logitsFlat(f, ws.Hs, slot * H, logits);
            this.softmaxFlat(logits, probs, V);

            let tokenID = 1;
            let best = -1;
            for (let token = 0; token < V; token++) {
                if (probs[token] > best) {
                    best = probs[token];
                    tokenID = token;
                }
            }

            return {
                tokenID,
                token: model.tokens[tokenID],
                probability: probs[tokenID],
                probabilities: Array.from(probs)
            };
        }

        // Generates a reply one token at a time using the GRU recurrence.
        // Validates temperature / top-k / top-p. A setting at its "off" value
        // (temperature 1, top-k 0, top-p 1) changes nothing, so each can be
        // tested on its own.
        normalizeSamplingOptions(options) {
            const temperature = options.temperature === undefined ? 1 : Number(options.temperature);
            const topK = options.topK === undefined ? 0 : Number(options.topK);
            const topP = options.topP === undefined ? 1 : Number(options.topP);

            if (!Number.isFinite(temperature) || temperature <= 0 || temperature > 5) {
                throw new Error("Temperature must be greater than 0 and no more than 5.");
            }
            if (!Number.isInteger(topK) || topK < 0) {
                throw new Error("Top-k must be a whole number, 0 or more (0 turns it off).");
            }
            if (!Number.isFinite(topP) || topP <= 0 || topP > 1) {
                throw new Error("Top-p must be greater than 0 and at most 1 (1 turns it off).");
            }

            return {temperature, topK, topP};
        }

        // Picks one token: temperature scaling, then top-k, then top-p
        // (nucleus), then a weighted random draw. PAD and BOS never qualify.
        sampleNextToken(logits, V, settings, random) {
            const ids = [];
            const scaled = [];
            let maxScore = -Infinity;

            for (let tokenID = 0; tokenID < V; tokenID++) {
                if (tokenID === 0 || tokenID === 2) continue;
                const score = logits[tokenID];
                if (!Number.isFinite(score)) {
                    throw new Error("Model generated an invalid output score.");
                }
                ids.push(tokenID);
                scaled.push(score / settings.temperature);
                if (scaled[scaled.length - 1] > maxScore) maxScore = scaled[scaled.length - 1];
            }

            let order = ids.map((_, i) => i).sort((a, b) => scaled[b] - scaled[a]);

            if (settings.topK > 0 && settings.topK < order.length) {
                order = order.slice(0, settings.topK);
            }

            // Softmax over the survivors, in sorted order.
            let probs = order.map(i => Math.exp(scaled[i] - maxScore));
            let total = probs.reduce((x, y) => x + y, 0);
            probs = probs.map(x => x / total);

            if (settings.topP < 1) {
                let cumulative = 0, keep = 0;
                for (; keep < probs.length; keep++) {
                    cumulative += probs[keep];
                    if (cumulative >= settings.topP) { keep++; break; }
                }
                order = order.slice(0, Math.max(1, keep));
                probs = probs.slice(0, order.length);
                total = probs.reduce((x, y) => x + y, 0);
                probs = probs.map(x => x / total);
            }

            let draw = random();
            for (let i = 0; i < order.length; i++) {
                draw -= probs[i];
                if (draw <= 0) return ids[order[i]];
            }
            return ids[order[order.length - 1]];
        }

        // `options` (optional): {sampling: true, temperature, topK, topP, seed}.
        // Without it, generation stays greedy with the repetition penalty and
        // trigram ban. With it, tokens are sampled and NO penalty or ban is
        // applied. Neither mode bans the previous token any more.
        generateLanguageResponse(prompt, model, vocabulary, maxTokens, options) {
            this.validateSequenceModel(model);
            this.validateVocabulary(vocabulary);

            if (typeof prompt !== "string") {
                throw new Error("The prompt must be text.");
            }

            this.checkVocabularyMatchesModel(
                vocabulary, model, "The supplied vocabulary does not match the model."
            );

            if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) {
                throw new Error("Maximum tokens must be from 1 to 512.");
            }

            const debug = this.debugLogs;
            const f = this.getFlat(model);
            const H = f.H, V = f.V;

            const sampling = !!(options && options.sampling);
            const samplingSettings = sampling ? this.normalizeSamplingOptions(options) : null;
            const random = (sampling && Number.isFinite(options.seed) && options.seed > 0)
                ? this.seededRandom(options.seed) : Math.random;

            console.log("========== GEF GRU GENERATION START ==========");
            console.log("GEF original prompt:", prompt);

            const promptIDs = this.encodeTextToIDs(prompt, vocabulary);
            if (promptIDs[promptIDs.length - 1] === 3) promptIDs.pop();

            if (debug) {
                console.log("GEF prompt tokens:", promptIDs.map((tokenID, position) => ({
                    position,
                    tokenID,
                    token: vocabulary.tokens[tokenID]
                })));
            }

            // Two hidden-state slots, alternated each step.
            const ws = this.createStepBuffers(H, 2);
            const logits = new Float64Array(V);
            let step = 0;

            const advance = tokenID => {
                const slot = step & 1;
                this.gruStepFlat(
                    f, tokenID,
                    step === 0 ? ws.zero : ws.Hs,
                    step === 0 ? 0 : ((step - 1) & 1) * H,
                    ws, slot
                );
                step++;
                return slot;
            };

            let slot = 0;

            // Process the entire prompt before predicting the first response token.
            for (let promptIndex = 0; promptIndex < promptIDs.length; promptIndex++) {
                const tokenID = promptIDs[promptIndex];
                slot = advance(tokenID);

                if (debug) {
                    console.log("GEF GRU prompt processing:", {
                        position: promptIndex,
                        tokenID,
                        token: vocabulary.tokens[tokenID],
                        updateGate: Array.from(ws.Z.subarray(slot * H, (slot + 1) * H), v => Number(v.toFixed(4))),
                        resetGate: Array.from(ws.R.subarray(slot * H, (slot + 1) * H), v => Number(v.toFixed(4))),
                        hiddenState: Array.from(ws.Hs.subarray(slot * H, (slot + 1) * H))
                    });
                }
            }

            if (promptIDs.length === 0) slot = 0;

            if (debug) {
                let saturated = 0;
                for (let h = 0; h < H; h++) {
                    if (Math.abs(ws.Hs[slot * H + h]) > 0.95) saturated++;
                }
                console.log("GEF saturated neurons:", saturated, "/", H);
            }

            const generatedTokenIDs = [];
            const repetitionCounts = new Map();
            let stoppedByEOS = false;
            let stoppedByRepetitionGuard = false;
            let rawTop5Logged = false;
            const rawPredictionProbabilities = new Float64Array(V);

            for (let genStep = 0; genStep < maxTokens; genStep++) {
                this.logitsFlat(f, ws.Hs, slot * H, logits);

                // Always show the model's genuine first-step predictions before
                // repetition penalties or hard bans change the generation scores.
                // This diagnostic does not alter logits, weights, or token selection.
                if (!rawTop5Logged) {
                    this.softmaxFlat(logits, rawPredictionProbabilities, V);

                    const rawTop5 = [];
                    for (let tokenID = 0; tokenID < V; tokenID++) {
                        // PAD and BOS are excluded by softmax and are not useful
                        // as generated response tokens.
                        if (tokenID === 0 || tokenID === 2) continue;
                        rawTop5.push({
                            rank: 0,
                            token: vocabulary.tokens[tokenID],
                            tokenID,
                            probability: rawPredictionProbabilities[tokenID]
                        });
                    }

                    rawTop5.sort((a, b) => b.probability - a.probability);
                    const displayedTop5 = rawTop5.slice(0, 5);
                    for (let i = 0; i < displayedTop5.length; i++) {
                        displayedTop5[i].rank = i + 1;
                    }

                    console.log(
                        "GEF RAW TOP-5 NEXT-TOKEN PREDICTIONS (before penalties/bans):",
                        displayedTop5
                    );
                    rawTop5Logged = true;
                }

                if (!sampling) {
                    for (const [tokenID, count] of repetitionCounts.entries()) {
                        if (tokenID !== 3) logits[tokenID] -= 2.5 + (count - 1) * 1.5;
                    }
                }

                // Hard ban (greedy mode only): never complete a trigram that
                // has already appeared. The old ban on the immediately
                // previous token is gone, since natural language repeats words.
                const generatedLength = generatedTokenIDs.length;
                const banned = new Set();

                if (!sampling && generatedLength > 0) {
                    const previousToken = generatedTokenIDs[generatedLength - 1];

                    if (generatedLength >= 2) {
                        const precedingToken = generatedTokenIDs[generatedLength - 2];

                        for (let i = 0; i <= generatedLength - 3; i++) {
                            if (generatedTokenIDs[i] === precedingToken &&
                                generatedTokenIDs[i + 1] === previousToken) {
                                banned.add(generatedTokenIDs[i + 2]);
                            }
                        }
                    }
                }

                // Greedy decoding: the softmax is monotonic, so the largest
                // logit is the largest probability. Ties keep the lowest ID.
                let bestTokenID = -1;
                let bestScore = -Infinity;

                if (sampling) {
                    bestTokenID = this.sampleNextToken(logits, V, samplingSettings, random);
                }

                for (let tokenID = 0; !sampling && tokenID < V; tokenID++) {
                    if (tokenID === 0 || tokenID === 2 || banned.has(tokenID)) continue;
                    const score = logits[tokenID];

                    if (!Number.isFinite(score)) {
                        throw new Error("Model generated an invalid output score.");
                    }

                    if (score > bestScore) {
                        bestScore = score;
                        bestTokenID = tokenID;
                    }
                }

                if (bestTokenID === -1) {
                    throw new Error("Could not select a valid next token.");
                }

                if (debug) {
                    for (const id of banned) logits[id] = -Infinity;
                    const probabilities = this.softmaxLanguage(logits);
                    const rankedTokens = Array.from(probabilities, (probability, tokenID) => ({
                        token: vocabulary.tokens[tokenID],
                        tokenID,
                        probability
                    })).sort((a, b) => b.probability - a.probability).slice(0, 5);

                    console.log("GEF GRU predictions at step " + genStep + ":", rankedTokens);
                    console.log("GEF selected token:", vocabulary.tokens[bestTokenID],
                        "ID:", bestTokenID, "probability:", probabilities[bestTokenID]);
                }

                if (bestTokenID === 3) {
                    stoppedByEOS = true;
                    console.log("GEF stopped because it generated EOS.");
                    break;
                }

                generatedTokenIDs.push(bestTokenID);
                repetitionCounts.set(bestTokenID,
                    (repetitionCounts.get(bestTokenID) || 0) + 1);

                if (generatedTokenIDs.length >= 6) {
                    const tail = generatedTokenIDs.slice(-6);
                    if (tail.every(id => id === tail[0])) {
                        generatedTokenIDs.splice(-6);
                        stoppedByRepetitionGuard = true;
                        console.warn("GEF repetition guard stopped generation.");
                        break;
                    }
                }

                // Feed the generated token through the GRU.
                slot = advance(bestTokenID);
            }

            const text = this.decodeIDsToText(generatedTokenIDs, vocabulary);
            console.log("========== GEF GRU GENERATION COMPLETE ==========");
            console.log("GEF response:", text);
            console.log("GEF generated token IDs:", generatedTokenIDs);
            console.log("GEF stopped by EOS:", stoppedByEOS);
            console.log("GEF stopped by repetition guard:", stoppedByRepetitionGuard);

            return {
                text,
                tokenIDs: generatedTokenIDs,
                generatedTokenCount: generatedTokenIDs.length,
                stoppedByEOS,
                stoppedByRepetitionGuard
            };
        }

        // =====================================================================
        // ENGINE 11: GENERATION QUALITY EVALUATION
        // ---------------------------------------------------------------------
        // Measures what GEF actually GENERATES, not just how well it predicts
        // the next token when handed the correct history. Everything here is
        // read-only: it calls generateLanguageResponse() exactly as the
        // "generate response" block does and never changes the model, the
        // tokenizer, the vocabulary IDs, training, the optimizer or the
        // generation algorithm.
        //
        //   run:      runGenerationTestSuite(model, vocabulary, suite, settings, label)
        //   compare:  compareGenerationReports([baselineReport, candidateReport, ...])
        //
        // Scores here are surface checks (is the response empty, only
        // punctuation, repetitive, never-ending, an echo of the prompt, ...).
        // They are not evidence that GEF understands anything.
        // =====================================================================

        // 53-bit string hash (cyrb53) as hex. Used for reproducibility
        // fingerprints, not for security.
        evalHash(text) {
            let h1 = 0xdeadbeef, h2 = 0x41c6ce57;

            for (let i = 0; i < text.length; i++) {
                const ch = text.charCodeAt(i);
                h1 = Math.imul(h1 ^ ch, 2654435761);
                h2 = Math.imul(h2 ^ ch, 1597334677);
            }

            h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
            h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
            h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
            h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);

            return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16);
        }

        // JSON with sorted keys, so equal data always hashes equally.
        evalCanonical(value) {
            if (value === null || value === undefined) return "null";
            if (typeof value !== "object") return JSON.stringify(value);
            if (Array.isArray(value)) return "[" + value.map(v => this.evalCanonical(v)).join(",") + "]";

            return "{" + Object.keys(value).sort()
                .filter(key => value[key] !== undefined)
                .map(key => JSON.stringify(key) + ":" + this.evalCanonical(value[key]))
                .join(",") + "}";
        }

        // Hash of every weight, so two checkpoints can be told apart exactly.
        evalFingerprintModel(flat) {
            let h1 = 0x9e3779b9, h2 = 0x85ebca6b;

            for (const name of ["emb", "uW", "uR", "uB", "rW", "rR", "rB", "cW", "cR", "cB", "oW", "oB"]) {
                const source = flat[name];
                const array = source instanceof Float64Array ? source : Float64Array.from(source);
                const words = new Uint32Array(array.buffer, array.byteOffset, array.length * 2);

                for (let i = 0; i < words.length; i++) {
                    h1 = Math.imul(h1 ^ words[i], 2654435761);
                    h2 = Math.imul(h2 ^ (words[i] + i), 1597334677);
                }

                h1 = Math.imul(h1 ^ array.length, 2246822507);
                h2 = Math.imul(h2 ^ array.length, 3266489909);
            }

            return (4294967296 * (2097151 & (h2 ^ (h1 >>> 15))) + ((h1 ^ (h2 >>> 13)) >>> 0)).toString(16);
        }

        evalSpeakerName(model) {
            // Same rule the training data preparation uses for the assistant name.
            return (model.identity && typeof model.identity.name === "string")
                ? (this.tokenize(model.identity.name)[0] || "gef")
                : "gef";
        }

        // --------------------------------------------------
        // Test suite
        // --------------------------------------------------

        // The fixed default suite. Editing it changes its hash, so reports
        // made with different suites are never silently compared.
        // expectedAny lists are surface keyword checks only (any one of the
        // words appearing in the response), and only where the answer is not
        // a matter of opinion.
        defaultGenerationSuite() {
            const items = (category, rows) => rows.map((row, index) => {
                const item = {
                    id: category + "-" + String(index + 1).padStart(2, "0"),
                    category,
                    prompt: row[0]
                };
                if (row[1]) item.expectedAny = row[1];
                return item;
            });

            return {
                name: "GEF default generation suite",
                version: "1",
                description: "40 fixed prompts in 5 categories. Replace or extend it with your own suite " +
                    "(same JSON shape). expectedAny is an optional list of words, any one of which " +
                    "appearing in the response counts as a surface keyword hit.",
                prompts: [].concat(
                    items("basic_conversation", [
                        ["hello"], ["hi how are you"], ["good morning"], ["what is your name"],
                        ["who are you"], ["what can you do"], ["thank you"], ["goodbye"]
                    ]),
                    items("definitions", [
                        ["what is an and gate"], ["what is an or gate"], ["what is a not gate"],
                        ["what is a bit"], ["what is a byte"], ["what is a logic gate"],
                        ["what is a truth table"], ["what is boolean algebra"]
                    ]),
                    items("factual_questions", [
                        ["how many bits are in a byte", ["8", "eight"]],
                        ["what does cpu stand for", ["central"]],
                        ["what is the capital of france", ["paris"]],
                        ["how many days are in a week", ["7", "seven"]],
                        ["what color is the sky on a clear day", ["blue"]],
                        ["what is two plus two", ["4", "four"]],
                        ["what does ram stand for", ["random"]],
                        ["which planet do we live on", ["earth"]]
                    ]),
                    items("logic_gate_explanations", [
                        ["explain how an and gate works"], ["explain how an or gate works"],
                        ["explain how a not gate works"], ["explain how a xor gate works"],
                        ["what does a nand gate do"], ["why is the nand gate called universal"],
                        ["what is the output of an and gate when both inputs are one", ["1", "one", "true", "high"]],
                        ["describe the truth table of an or gate"]
                    ]),
                    items("simple_reasoning", [
                        ["if a is one and b is zero what is a and b", ["0", "zero", "false"]],
                        ["if a is one and b is zero what is a or b", ["1", "one", "true"]],
                        ["what is not one", ["0", "zero", "false"]],
                        ["which is bigger five or three", ["five", "5"]],
                        ["if it rains the ground gets wet and it is raining so is the ground wet", ["yes", "wet"]],
                        ["if all cats are animals and tom is a cat is tom an animal", ["yes", "animal"]],
                        ["what comes after the number three", ["4", "four"]],
                        ["if both inputs of an and gate are zero what is the output", ["0", "zero", "false", "low"]]
                    ])
                )
            };
        }

        // Validates a suite and returns a clean copy with a content hash.
        normalizeGenerationSuite(input) {
            let source = input;
            if (Array.isArray(source)) source = {name: "custom suite", version: "1", prompts: source};

            if (!source || typeof source !== "object" || !Array.isArray(source.prompts) || source.prompts.length === 0) {
                throw new Error('A generation suite must look like {"prompts":[{"category":"...","prompt":"..."}]} with at least one prompt.');
            }

            if (source.prompts.length > 500) {
                throw new Error("A generation suite can hold at most 500 prompts.");
            }

            const seen = new Set();
            const counters = new Map();
            const prompts = source.prompts.map((raw, index) => {
                if (!raw || typeof raw !== "object" || typeof raw.prompt !== "string" || !raw.prompt.trim()) {
                    throw new Error("Suite prompt " + (index + 1) + " needs a non-empty prompt text.");
                }

                if (raw.prompt.length > 2000) {
                    throw new Error("Suite prompt " + (index + 1) + " is longer than 2000 characters.");
                }

                const category = typeof raw.category === "string" && raw.category.trim()
                    ? raw.category.trim().slice(0, 60) : "uncategorized";

                let id = raw.id;
                if (id === undefined || id === null || id === "") {
                    const next = (counters.get(category) || 0) + 1;
                    counters.set(category, next);
                    id = category + "-" + String(next).padStart(2, "0");
                }

                id = String(id);
                if (seen.has(id)) throw new Error('Suite prompt ids must be unique; "' + id + '" appears twice.');
                seen.add(id);

                const item = {id, category, prompt: raw.prompt.trim()};

                if (raw.reference !== undefined && raw.reference !== null && raw.reference !== "") {
                    if (typeof raw.reference !== "string") {
                        throw new Error("Suite prompt " + id + ": reference must be text.");
                    }
                    item.reference = raw.reference.trim();
                }

                if (raw.expectedAny !== undefined && raw.expectedAny !== null) {
                    if (!Array.isArray(raw.expectedAny) || raw.expectedAny.length === 0 ||
                        raw.expectedAny.some(word => typeof word !== "string" || !word.trim())) {
                        throw new Error("Suite prompt " + id + ": expectedAny must be a non-empty list of words.");
                    }
                    item.expectedAny = raw.expectedAny.map(word => word.trim().toLowerCase());
                }

                return item;
            });

            const suite = {
                name: typeof source.name === "string" && source.name.trim() ? source.name.trim().slice(0, 100) : "custom suite",
                version: source.version === undefined ? "1" : String(source.version).slice(0, 30),
                prompts
            };

            if (source.recommendedSettings && typeof source.recommendedSettings === "object") {
                suite.recommendedSettings = {...source.recommendedSettings};
            }

            suite.hash = this.evalHash(this.evalCanonical({
                name: suite.name, version: suite.version, prompts: suite.prompts,
                recommendedSettings: suite.recommendedSettings
            }));

            return suite;
        }

        // Builds a suite from training-style examples ({prompt, response}, or
        // {text: "user: ... gef: ..."}). Examples are picked with a seeded
        // shuffle, so the same seed always gives the same suite. The response
        // becomes the reference, which enables the teacher-forced comparison.
        buildGenerationSuiteFromDataset(dataset, count, seed, category, speaker) {
            if (!Array.isArray(dataset) || dataset.length === 0) {
                throw new Error("Dataset must be a non-empty array of examples.");
            }

            if (!Number.isInteger(count) || count < 1 || count > 500) {
                throw new Error("Count must be a whole number from 1 to 500.");
            }

            if (!Number.isFinite(seed)) throw new Error("Seed must be a finite number.");

            const label = typeof category === "string" && category.trim() ? category.trim().slice(0, 60) : "dataset";
            const assistant = typeof speaker === "string" && speaker.trim() ? speaker.trim().toLowerCase() : "gef";
            const escaped = assistant.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            const textPattern = new RegExp("^\\s*user\\s*:\\s*([\\s\\S]*?)\\s*\\b" + escaped + "\\s*:\\s*([\\s\\S]*?)\\s*(?:\\buser\\s*:[\\s\\S]*)?$", "i");

            const pairs = [];
            let usedTemplate = null;

            for (const sample of dataset) {
                if (sample && typeof sample.prompt === "string" && typeof sample.response === "string" &&
                    sample.prompt.trim() && sample.response.trim()) {
                    pairs.push({prompt: sample.prompt.trim(), reference: sample.response.trim()});
                    usedTemplate = usedTemplate || "{prompt}";
                } else if (sample && typeof sample.text === "string") {
                    const match = textPattern.exec(sample.text);
                    if (match && match[1].trim() && match[2].trim()) {
                        pairs.push({prompt: match[1].trim(), reference: match[2].trim()});
                        usedTemplate = usedTemplate || "user: {prompt} {speaker}:";
                    }
                }
            }

            if (pairs.length === 0) {
                throw new Error('No usable examples. Use {"prompt":"...","response":"..."} items, or {"text":"user: ... ' +
                    assistant + ': ..."} items.');
            }

            const order = this.shuffleArray(pairs.map((_, i) => i), this.seededRandom(seed));
            const chosen = order.slice(0, Math.min(count, pairs.length)).sort((a, b) => a - b);

            return {
                name: "suite from dataset",
                version: "seed-" + seed,
                description: "Prompts taken from " + chosen.length + " of " + pairs.length +
                    " usable dataset examples. The reference is the dataset's own response.",
                recommendedSettings: {promptTemplate: usedTemplate},
                prompts: chosen.map((index, n) => ({
                    id: label + "-" + String(n + 1).padStart(3, "0"),
                    category: label,
                    prompt: pairs[index].prompt,
                    reference: pairs[index].reference
                }))
            };
        }

        // --------------------------------------------------
        // Settings
        // --------------------------------------------------
        normalizeGenerationSettings(input, suite) {
            const source = input === undefined || input === null ? {} : input;

            if (typeof source !== "object" || Array.isArray(source)) {
                throw new Error("Generation settings must be a JSON object.");
            }

            const allowed = ["maxTokens", "decoding", "temperature", "topK", "topP", "seed",
                "promptTemplate", "traceDetail", "traceTopK", "quietConsole", "repetition"];

            for (const key of Object.keys(source)) {
                if (!allowed.includes(key)) {
                    throw new Error('Unknown generation setting "' + key + '". Allowed: ' + allowed.join(", ") + ".");
                }
            }

            const settings = {};

            settings.maxTokens = source.maxTokens === undefined ? 50 : source.maxTokens;
            if (!Number.isInteger(settings.maxTokens) || settings.maxTokens < 1 || settings.maxTokens > 512) {
                throw new Error("maxTokens must be a whole number from 1 to 512.");
            }

            settings.decoding = source.decoding === undefined ? "greedy" : source.decoding;
            if (settings.decoding !== "greedy" && settings.decoding !== "sampled") {
                throw new Error('decoding must be "greedy" (the default, same as the generate response block) or "sampled".');
            }

            if (settings.decoding === "sampled") {
                const sampling = this.normalizeSamplingOptions({
                    temperature: source.temperature === undefined ? 0.8 : source.temperature,
                    topK: source.topK, topP: source.topP
                });
                settings.temperature = sampling.temperature;
                settings.topK = sampling.topK;
                settings.topP = sampling.topP;
                settings.seed = source.seed === undefined ? 12345 : source.seed;

                if (!Number.isInteger(settings.seed) || settings.seed < 1) {
                    throw new Error("seed must be a whole number of at least 1 so sampled runs are reproducible.");
                }
            } else if (source.temperature !== undefined || source.topK !== undefined ||
                source.topP !== undefined || source.seed !== undefined) {
                throw new Error('temperature, topK, topP and seed only apply when decoding is "sampled".');
            }

            // Template precedence: explicit setting, then the suite's own
            // recommendation, then the standard "user: ... gef:" format.
            let templateSource = "default";
            let template = "user: {prompt} {speaker}:";

            if (suite && suite.recommendedSettings && typeof suite.recommendedSettings.promptTemplate === "string") {
                template = suite.recommendedSettings.promptTemplate;
                templateSource = "suite";
            }

            if (source.promptTemplate !== undefined) {
                template = source.promptTemplate;
                templateSource = "settings";
            }

            if (typeof template !== "string" || !template.includes("{prompt}") || template.length > 500) {
                throw new Error("promptTemplate must be text containing {prompt}. {speaker} is optional.");
            }

            settings.promptTemplate = template;
            settings.promptTemplateSource = templateSource;

            settings.traceDetail = source.traceDetail === undefined ? "full" : source.traceDetail;
            if (!["full", "first-token-only", "off"].includes(settings.traceDetail)) {
                throw new Error('traceDetail must be "full", "first-token-only" or "off".');
            }

            settings.traceTopK = source.traceTopK === undefined ? 3 : source.traceTopK;
            if (!Number.isInteger(settings.traceTopK) || settings.traceTopK < 1 || settings.traceTopK > 10) {
                throw new Error("traceTopK must be a whole number from 1 to 10.");
            }

            settings.quietConsole = source.quietConsole === undefined ? true : !!source.quietConsole;

            const rep = source.repetition === undefined ? {} : source.repetition;
            if (!rep || typeof rep !== "object" || Array.isArray(rep)) {
                throw new Error("repetition must be an object of thresholds.");
            }

            const repAllowed = ["maxTokenRun", "repeatedBigramCount", "repeatedPhraseLength",
                "repeatedPhraseCount", "dominantTokenFraction"];
            for (const key of Object.keys(rep)) {
                if (!repAllowed.includes(key)) {
                    throw new Error('Unknown repetition threshold "' + key + '". Allowed: ' + repAllowed.join(", ") + ".");
                }
            }

            settings.repetition = {
                maxTokenRun: rep.maxTokenRun === undefined ? 3 : rep.maxTokenRun,
                repeatedBigramCount: rep.repeatedBigramCount === undefined ? 3 : rep.repeatedBigramCount,
                repeatedPhraseLength: rep.repeatedPhraseLength === undefined ? 3 : rep.repeatedPhraseLength,
                repeatedPhraseCount: rep.repeatedPhraseCount === undefined ? 2 : rep.repeatedPhraseCount,
                dominantTokenFraction: rep.dominantTokenFraction === undefined ? 0.5 : rep.dominantTokenFraction
            };

            for (const key of ["maxTokenRun", "repeatedBigramCount", "repeatedPhraseLength", "repeatedPhraseCount"]) {
                if (!Number.isInteger(settings.repetition[key]) || settings.repetition[key] < 2) {
                    throw new Error("repetition." + key + " must be a whole number of at least 2.");
                }
            }

            if (!(settings.repetition.dominantTokenFraction > 0 && settings.repetition.dominantTokenFraction <= 1)) {
                throw new Error("repetition.dominantTokenFraction must be above 0 and at most 1.");
            }

            // The subset that changes WHAT is generated (not how it is reported).
            settings.generationHash = this.evalHash(this.evalCanonical({
                maxTokens: settings.maxTokens, decoding: settings.decoding,
                temperature: settings.temperature, topK: settings.topK, topP: settings.topP,
                seed: settings.seed, promptTemplate: settings.promptTemplate
            }));

            return settings;
        }

        evalFillTemplate(template, prompt, speaker) {
            return template.split("{prompt}").join(prompt).split("{speaker}").join(speaker);
        }

        // --------------------------------------------------
        // Per-step diagnostics (read-only)
        // --------------------------------------------------

        // Looks at one next-token distribution without changing anything.
        // Returns the top-k tokens (ordered by score, ties to the lowest ID,
        // the same tie rule the greedy generator uses), entropy, P(EOS),
        // P(UNK), and the rank/probability of the token that was chosen and
        // of any "probe" tokens.
        evalStepDiagnostics(logits, probs, V, vocabulary, topK, chosenID, probeIDs) {
            const top = [];
            let entropy = 0;

            for (let id = 0; id < V; id++) {
                if (id === 0 || id === 2) continue;

                const p = probs[id];
                if (p > 0) entropy -= p * Math.log(p);

                const score = logits[id];
                if (top.length < topK || score > logits[top[top.length - 1]]) {
                    let position = top.length;
                    while (position > 0 && score > logits[top[position - 1]]) position--;
                    top.splice(position, 0, id);
                    if (top.length > topK) top.pop();
                }
            }

            const rankOf = target => {
                if (target === 0 || target === 2 || target < 0 || target >= V) return null;
                const targetScore = logits[target];
                let rank = 1;

                for (let id = 0; id < V; id++) {
                    if (id === 0 || id === 2 || id === target) continue;
                    if (logits[id] > targetScore || (logits[id] === targetScore && id < target)) rank++;
                }

                return rank;
            };

            const describe = (id, rank) => ({
                rank,
                token: vocabulary.tokens[id],
                tokenID: id,
                probability: probs[id]
            });

            const result = {
                top: top.map((id, index) => describe(id, index + 1)),
                entropy,
                pEOS: probs[3],
                pUNK: probs[1],
                top1Probability: probs[top[0]],
                top1Margin: top.length > 1 ? probs[top[0]] - probs[top[1]] : probs[top[0]],
                chosen: null,
                probes: null
            };

            if (chosenID !== null && chosenID !== undefined) {
                result.chosen = describe(chosenID, rankOf(chosenID));
            }

            if (probeIDs && probeIDs.length) {
                result.probes = probeIDs.map(id => describe(id, rankOf(id)));
            }

            return result;
        }

        // Re-reads the model's raw next-token distribution at every step of a
        // generation that already happened. It feeds the prompt and the tokens
        // that generateLanguageResponse() actually returned through the same
        // GRU primitives, so the distributions are exactly the ones the
        // generator saw. Nothing here selects tokens or changes any state.
        evalReplayGeneration(f, vocabulary, promptIDs, generatedIDs, includeEOSStep, topK, keepTrace, probeIDs) {
            const V = f.V, H = f.H;
            const ws = this.createStepBuffers(H, 2);
            const logits = new Float64Array(V);
            const probs = new Float64Array(V);
            let step = 0;
            let slot = 0;

            const advance = tokenID => {
                const s = step & 1;
                this.gruStepFlat(
                    f, tokenID,
                    step === 0 ? ws.zero : ws.Hs,
                    step === 0 ? 0 : ((step - 1) & 1) * H,
                    ws, s
                );
                step++;
                return s;
            };

            for (let i = 0; i < promptIDs.length; i++) slot = advance(promptIDs[i]);
            if (promptIDs.length === 0) slot = 0;

            const steps = generatedIDs.length + (includeEOSStep ? 1 : 0);
            const trace = [];
            let firstToken = null;
            let laterSteps = 0, divertedLaterSteps = 0;
            let firstChosenRank = null;

            for (let i = 0; i < Math.max(steps, 1); i++) {
                this.logitsFlat(f, ws.Hs, slot * H, logits);
                this.softmaxFlat(logits, probs, V);

                const chosenID = i < steps ? (i < generatedIDs.length ? generatedIDs[i] : 3) : null;
                const info = this.evalStepDiagnostics(
                    logits, probs, V, vocabulary, i === 0 ? 5 : topK, chosenID, i === 0 ? probeIDs : null
                );

                if (i === 0) {
                    firstToken = {
                        top5: info.top,
                        probabilityOfEOS: info.pEOS,
                        probabilityOfUNK: info.pUNK,
                        top1Probability: info.top1Probability,
                        top1Margin: info.top1Margin,
                        entropyNats: info.entropy,
                        effectiveChoices: Math.exp(info.entropy),
                        referenceFirstToken: info.probes ? info.probes[0] : null
                    };
                    if (info.chosen) firstChosenRank = info.chosen.rank;
                }

                if (info.chosen) {
                    if (i >= 1) {
                        laterSteps++;
                        if (info.chosen.rank > 1) divertedLaterSteps++;
                    }

                    if (keepTrace) {
                        trace.push({
                            step: i,
                            chosenToken: info.chosen.token,
                            chosenTokenID: info.chosen.tokenID,
                            chosenProbability: info.chosen.probability,
                            chosenRank: info.chosen.rank,
                            rawTop: info.top.map(t => ({token: t.token, tokenID: t.tokenID, probability: t.probability})),
                            probabilityOfEOS: info.pEOS,
                            entropyNats: info.entropy
                        });
                    }
                }

                if (i < generatedIDs.length && i + 1 < steps) slot = advance(generatedIDs[i]);
            }

            return {
                firstToken, trace, firstChosenRank,
                stepStats: {steps, laterSteps, divertedLaterSteps}
            };
        }

        // Teacher forcing: hand the model the prompt and the REFERENCE
        // response, and measure how well it predicts each reference token
        // (then EOS). This is what the training/validation loss measures; it
        // is the number to put next to the free-running result.
        evalTeacherForced(f, vocabulary, promptIDs, referenceIDs) {
            const V = f.V, H = f.H;
            const ws = this.createStepBuffers(H, 2);
            const logits = new Float64Array(V);
            let step = 0;
            let slot = 0;

            const advance = tokenID => {
                const s = step & 1;
                this.gruStepFlat(
                    f, tokenID,
                    step === 0 ? ws.zero : ws.Hs,
                    step === 0 ? 0 : ((step - 1) & 1) * H,
                    ws, s
                );
                step++;
                return s;
            };

            for (let i = 0; i < promptIDs.length; i++) slot = advance(promptIDs[i]);

            const targets = referenceIDs.concat([3]);
            let total = 0, correct = 0, firstLoss = null, eosLoss = null;

            for (let i = 0; i < targets.length; i++) {
                this.logitsFlat(f, ws.Hs, slot * H, logits);

                const target = targets[i];
                const loss = this.crossEntropyFromLogits(logits, V, target);
                total += loss;
                if (i === 0) firstLoss = loss;
                if (i === targets.length - 1) eosLoss = loss;

                let best = -1, bestScore = -Infinity;
                for (let id = 0; id < V; id++) {
                    if (id === 0 || id === 2) continue;
                    if (logits[id] > bestScore) { bestScore = logits[id]; best = id; }
                }
                if (best === target) correct++;

                if (i < targets.length - 1) slot = advance(target);
            }

            return {
                targetTokenCount: targets.length,
                meanLoss: total / targets.length,
                top1Accuracy: correct / targets.length,
                firstTokenLoss: firstLoss,
                eosLoss
            };
        }

        // --------------------------------------------------
        // Text / repetition analysis
        // --------------------------------------------------
        evalIsPunctuation(token) {
            return /^[^\p{L}\p{N}]+$/u.test(token);
        }

        evalAnalyzeRepetition(tokens, promptTokens, thresholds) {
            const n = tokens.length;
            const unigram = new Map();
            let longestRun = n > 0 ? 1 : 0, run = 1, runToken = n > 0 ? tokens[0] : null, longestRunToken = runToken;

            for (let i = 0; i < n; i++) {
                unigram.set(tokens[i], (unigram.get(tokens[i]) || 0) + 1);

                if (i > 0) {
                    if (tokens[i] === tokens[i - 1]) {
                        run++;
                        if (run > longestRun) { longestRun = run; longestRunToken = tokens[i]; }
                    } else {
                        run = 1;
                    }
                }
            }

            let dominantToken = null, dominantCount = 0;
            for (const [token, count] of unigram) {
                if (count > dominantCount) { dominantCount = count; dominantToken = token; }
            }

            const repeatedPhrases = [];
            let maxBigramCount = n >= 2 ? 1 : 0;
            let uniqueBigrams = 0;

            for (let length = 2; length <= Math.min(6, n); length++) {
                const counts = new Map();
                for (let i = 0; i + length <= n; i++) {
                    const key = tokens.slice(i, i + length).join(" ");
                    counts.set(key, (counts.get(key) || 0) + 1);
                }

                if (length === 2) {
                    uniqueBigrams = counts.size;
                    for (const count of counts.values()) if (count > maxBigramCount) maxBigramCount = count;
                }

                for (const [phrase, count] of counts) {
                    if (count >= 2) repeatedPhrases.push({phrase, length, count});
                }
            }

            repeatedPhrases.sort((a, b) => (b.count * b.length) - (a.count * a.length) || b.length - a.length);

            const reasons = [];
            if (longestRun >= thresholds.maxTokenRun) {
                reasons.push("token \"" + longestRunToken + "\" repeated " + longestRun + " times in a row");
            }
            if (maxBigramCount >= thresholds.repeatedBigramCount) {
                reasons.push("a two-token phrase occurs " + maxBigramCount + " times");
            }
            const phrase = repeatedPhrases.find(p => p.length >= thresholds.repeatedPhraseLength &&
                p.count >= thresholds.repeatedPhraseCount);
            if (phrase) {
                reasons.push("the " + phrase.length + "-token phrase \"" + phrase.phrase + "\" occurs " + phrase.count + " times");
            }
            if (n >= 8 && dominantCount / n >= thresholds.dominantTokenFraction) {
                reasons.push("token \"" + dominantToken + "\" makes up " + Math.round(100 * dominantCount / n) + "% of the response");
            }

            // How much of the response is lifted straight from the prompt?
            const promptSet = new Set(promptTokens);
            let overlapping = 0;
            for (const token of tokens) if (promptSet.has(token)) overlapping++;

            let longestEcho = 0;
            if (n > 0 && promptTokens.length > 0) {
                let previous = new Array(promptTokens.length + 1).fill(0);
                for (let i = 1; i <= n; i++) {
                    const current = new Array(promptTokens.length + 1).fill(0);
                    for (let j = 1; j <= promptTokens.length; j++) {
                        if (tokens[i - 1] === promptTokens[j - 1]) {
                            current[j] = previous[j - 1] + 1;
                            if (current[j] > longestEcho) longestEcho = current[j];
                        }
                    }
                    previous = current;
                }
            }

            return {
                tokenCount: n,
                uniqueTokens: unigram.size,
                distinct1: n > 0 ? unigram.size / n : null,
                distinct2: n >= 2 ? uniqueBigrams / (n - 1) : null,
                longestTokenRun: longestRun,
                dominantToken,
                dominantTokenFraction: n > 0 ? dominantCount / n : null,
                maxBigramCount,
                repeatedPhrases: repeatedPhrases.slice(0, 5),
                excessive: reasons.length > 0,
                reasons,
                promptTokenOverlap: n > 0 ? overlapping / n : null,
                longestPromptEchoRun: longestEcho
            };
        }

        // Bag-of-tokens F1 between two token lists (surface overlap only).
        evalTokenF1(candidate, reference) {
            if (candidate.length === 0 || reference.length === 0) return 0;

            const counts = new Map();
            for (const token of reference) counts.set(token, (counts.get(token) || 0) + 1);

            let overlap = 0;
            for (const token of candidate) {
                const left = counts.get(token) || 0;
                if (left > 0) { overlap++; counts.set(token, left - 1); }
            }

            if (overlap === 0) return 0;
            const precision = overlap / candidate.length;
            const recall = overlap / reference.length;
            return 2 * precision * recall / (precision + recall);
        }

        // --------------------------------------------------
        // One prompt
        // --------------------------------------------------
        evalRunOnePrompt(item, index, ctx) {
            const {model, vocabulary, f, settings, speaker, vocabMap} = ctx;
            const fullPrompt = this.evalFillTemplate(settings.promptTemplate, item.prompt, speaker);

            // Exactly what generateLanguageResponse() does to the prompt.
            const encodedIDs = this.encodeTextToIDs(fullPrompt, vocabulary);
            const promptIDs = encodedIDs.slice();
            if (promptIDs[promptIDs.length - 1] === 3) promptIDs.pop();
            const promptTokens = promptIDs.map(id => vocabulary.tokens[id]);
            const unknownWords = Array.from(new Set(
                this.tokenize(fullPrompt).filter(word => !vocabMap.has(word))
            ));

            // The real generation call, with the same arguments the
            // "generate response" blocks pass.
            let options;
            if (settings.decoding === "sampled") {
                options = {
                    sampling: true, temperature: settings.temperature,
                    topK: settings.topK, topP: settings.topP,
                    seed: 1 + ((settings.seed + (index + 1) * 7919) % 2147483646)
                };
            }

            const started = now();
            let result;
            const savedLog = console.log, savedWarn = console.warn;

            if (settings.quietConsole) { console.log = () => {}; console.warn = () => {}; }
            try {
                result = this.generateLanguageResponse(fullPrompt, model, vocabulary, settings.maxTokens, options);
            } finally {
                console.log = savedLog;
                console.warn = savedWarn;
            }
            const generationMs = now() - started;

            const generatedIDs = result.tokenIDs.slice();
            const generatedTokens = generatedIDs.map(id => vocabulary.tokens[id]);
            const stopReason = result.stoppedByEOS
                ? (generatedIDs.length === 0 ? "immediate_eos" : "eos")
                : (result.stoppedByRepetitionGuard ? "repetition_guard" : "max_tokens");

            // Reference-based probes (only when the suite supplies a reference).
            let referenceIDs = null, referenceTokens = null;
            if (item.reference) {
                referenceTokens = this.tokenize(item.reference);
                referenceIDs = referenceTokens.map(word => vocabMap.has(word) ? vocabMap.get(word) : 1);
            }

            const replay = this.evalReplayGeneration(
                f, vocabulary, promptIDs, generatedIDs, result.stoppedByEOS,
                settings.traceTopK, settings.traceDetail === "full",
                referenceIDs && referenceIDs.length ? [referenceIDs[0]] : null
            );

            // Greedy decoding must start with the model's own top choice: no
            // penalty or ban exists yet at step 0. If this ever disagrees, the
            // diagnostics and the generator are no longer looking at the same
            // thing, and the report says so.
            let consistency = {checked: false, firstTokenMatchesRawTop1: null};
            if (settings.decoding === "greedy" && replay.firstChosenRank !== null) {
                consistency = {checked: true, firstTokenMatchesRawTop1: replay.firstChosenRank === 1};
            }

            const repetition = this.evalAnalyzeRepetition(generatedTokens, promptTokens, settings.repetition);
            const unknownCount = generatedIDs.filter(id => id === 1).length;
            const allPunctuation = generatedTokens.length > 0 && generatedTokens.every(t => this.evalIsPunctuation(t));
            const unknownFraction = generatedTokens.length ? unknownCount / generatedTokens.length : 0;

            const flags = {
                emptyResponse: generatedIDs.length === 0,
                immediateEOS: stopReason === "immediate_eos",
                repetitionGuardEmptied: generatedIDs.length === 0 && result.stoppedByRepetitionGuard,
                punctuationOnly: allPunctuation,
                veryShort: generatedIDs.length > 0 && generatedIDs.length <= 2,
                unknownHeavy: unknownFraction >= 0.3,
                excessiveRepetition: repetition.excessive,
                echoesPrompt: repetition.longestPromptEchoRun >= 4,
                repetitionGuardStopped: result.stoppedByRepetitionGuard,
                hitTokenLimitWithoutEOS: stopReason === "max_tokens"
            };

            const failureFlags = Object.keys(flags).filter(name => flags[name]);

            const out = {
                id: item.id,
                category: item.category,
                prompt: item.prompt,
                fullPrompt,
                encoding: {
                    encodedTokenIDs: encodedIDs,
                    fedTokenIDs: promptIDs,
                    fedTokens: promptTokens,
                    fedTokenCount: promptIDs.length,
                    unknownTokenCount: promptIDs.filter(id => id === 1).length,
                    unknownWords
                },
                firstToken: replay.firstToken,
                generation: {
                    tokenIDs: generatedIDs,
                    tokens: generatedTokens,
                    text: result.text,
                    tokenCount: generatedIDs.length,
                    stoppedByEOS: !!result.stoppedByEOS,
                    stoppedByRepetitionGuard: !!result.stoppedByRepetitionGuard,
                    repetitionGuardRemovedTokens: result.stoppedByRepetitionGuard ? 6 : 0,
                    stopReason,
                    unknownTokenCount: unknownCount
                },
                repetition,
                flags,
                failureFlags,
                flagFree: failureFlags.length === 0,
                stepStats: replay.stepStats,
                consistency,
                trace: settings.traceDetail === "full" ? replay.trace : null,
                timing: {generationMs}
            };

            if (item.reference) {
                const forced = referenceIDs.length
                    ? this.evalTeacherForced(f, vocabulary, promptIDs, referenceIDs) : null;
                let divergence = null;
                const limit = Math.min(generatedTokens.length, referenceTokens.length);
                for (let i = 0; i < limit; i++) {
                    if (generatedTokens[i] !== referenceTokens[i] &&
                        !(generatedIDs[i] === 1 && referenceIDs[i] === 1)) { divergence = i; break; }
                }
                if (divergence === null && generatedTokens.length !== referenceTokens.length) divergence = limit;

                const exact = generatedTokens.length === referenceTokens.length && divergence === null;

                out.reference = {
                    text: item.reference,
                    tokens: referenceTokens,
                    tokenIDs: referenceIDs,
                    unknownTokenCount: referenceIDs.filter(id => id === 1).length,
                    exactMatch: exact,
                    tokenF1: this.evalTokenF1(generatedTokens, referenceTokens),
                    firstDivergenceIndex: divergence,
                    firstReferenceToken: replay.firstToken.referenceFirstToken,
                    teacherForced: forced,
                    note: "tokenF1 and exactMatch are surface overlap with one reference answer. " +
                        "teacherForced is what the training/validation loss measures."
                };
                delete out.firstToken.referenceFirstToken;
            } else {
                delete out.firstToken.referenceFirstToken;
            }

            if (item.expectedAny) {
                const present = new Set(generatedTokens);
                const found = item.expectedAny.filter(word => {
                    const parts = this.tokenize(word);
                    if (parts.length <= 1) return present.has(parts[0]);
                    for (let i = 0; i + parts.length <= generatedTokens.length; i++) {
                        if (parts.every((part, k) => generatedTokens[i + k] === part)) return true;
                    }
                    return false;
                });

                out.keywords = {
                    expectedAny: item.expectedAny,
                    found,
                    hit: found.length > 0,
                    expectedInVocabulary: item.expectedAny.filter(word => this.tokenize(word).every(p => vocabMap.has(p))),
                    note: "Surface keyword check only: a hit does not show understanding, a miss does not show its absence."
                };
            }

            return out;
        }

        // --------------------------------------------------
        // Summaries and findings
        // --------------------------------------------------
        evalSummarize(results, settings) {
            const ok = results.filter(r => !r.error);
            const n = ok.length;
            const mean = list => {
                const values = list.filter(x => x !== null && x !== undefined && Number.isFinite(x));
                return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
            };
            const rate = predicate => (n ? ok.filter(predicate).length / n : null);
            const median = list => {
                if (!list.length) return null;
                const sorted = list.slice().sort((a, b) => a - b);
                const mid = sorted.length >> 1;
                return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
            };

            const counts = ok.map(r => r.generation.tokenCount);
            const firstTokenName = r => (r.generation.tokenCount > 0 ? r.generation.tokens[0]
                : (r.generation.stopReason === "immediate_eos" ? "<EOS>" : "<none>"));

            const modes = new Map();
            for (const r of ok) modes.set(firstTokenName(r), (modes.get(firstTokenName(r)) || 0) + 1);
            const firstTokenModes = Array.from(modes, ([token, count]) => ({token, count, share: count / n}))
                .sort((a, b) => b.count - a.count || (a.token < b.token ? -1 : 1)).slice(0, 5);

            const texts = new Map();
            for (const r of ok) {
                const key = r.generation.text.trim().toLowerCase();
                if (!texts.has(key)) texts.set(key, []);
                texts.get(key).push(r.id);
            }
            const textGroups = Array.from(texts, ([text, ids]) => ({text, count: ids.length, promptIDs: ids}))
                .sort((a, b) => b.count - a.count || (a.text < b.text ? -1 : 1));
            const identicalResponseGroups = textGroups.filter(g => g.count >= 2).slice(0, 10);

            let laterSteps = 0, diverted = 0;
            for (const r of ok) {
                laterSteps += r.stepStats.laterSteps;
                diverted += r.stepStats.divertedLaterSteps;
            }

            const withRef = ok.filter(r => r.reference && r.reference.teacherForced);
            const withKeywords = ok.filter(r => r.keywords);

            const metrics = {
                promptCount: n,
                meanPromptTokens: mean(ok.map(r => r.encoding.fedTokenCount)),
                promptsWithUnknownWordsRate: rate(r => r.encoding.unknownWords.length > 0),
                meanGeneratedTokens: mean(counts),
                medianGeneratedTokens: median(counts),
                emptyResponseRate: rate(r => r.flags.emptyResponse),
                immediateEOSRate: rate(r => r.flags.immediateEOS),
                punctuationOnlyRate: rate(r => r.flags.punctuationOnly),
                veryShortRate: rate(r => r.flags.veryShort),
                stoppedByEOSRate: rate(r => r.generation.stoppedByEOS),
                hitTokenLimitWithoutEOSRate: rate(r => r.flags.hitTokenLimitWithoutEOS),
                repetitionGuardStopRate: rate(r => r.flags.repetitionGuardStopped),
                excessiveRepetitionRate: rate(r => r.flags.excessiveRepetition),
                unknownHeavyRate: rate(r => r.flags.unknownHeavy),
                echoesPromptRate: rate(r => r.flags.echoesPrompt),
                flagFreeRate: rate(r => r.flagFree),
                meanDistinct1: mean(ok.map(r => r.repetition.distinct1)),
                meanDistinct2: mean(ok.map(r => r.repetition.distinct2)),
                distinctResponseRatio: n ? texts.size / n : null,
                mostCommonResponseShare: n ? textGroups[0].count / n : null,
                firstTokenModeShare: n ? firstTokenModes[0].count / n : null,
                meanFirstTokenPEOS: mean(ok.map(r => r.firstToken.probabilityOfEOS)),
                meanFirstTokenTop1Probability: mean(ok.map(r => r.firstToken.top1Probability)),
                meanFirstTokenEntropy: mean(ok.map(r => r.firstToken.entropyNats)),
                meanFirstTokenMargin: mean(ok.map(r => r.firstToken.top1Margin)),
                penaltyDivertedStepRate: settings.decoding === "greedy" && laterSteps > 0 ? diverted / laterSteps : null,
                referencePromptCount: withRef.length,
                meanTeacherForcedLoss: mean(withRef.map(r => r.reference.teacherForced.meanLoss)),
                meanTeacherForcedTop1Accuracy: mean(withRef.map(r => r.reference.teacherForced.top1Accuracy)),
                meanTokenF1: mean(withRef.map(r => r.reference.tokenF1)),
                exactMatchRate: withRef.length ? withRef.filter(r => r.reference.exactMatch).length / withRef.length : null,
                meanFirstTokenReferenceRank: mean(withRef.map(r => (r.reference.firstReferenceToken
                    ? r.reference.firstReferenceToken.rank : null))),
                keywordPromptCount: withKeywords.length,
                keywordHitRate: withKeywords.length ? withKeywords.filter(r => r.keywords.hit).length / withKeywords.length : null
            };

            return {metrics, firstTokenModes, mostCommonResponse: n ? textGroups[0] : null, identicalResponseGroups};
        }

        evalBuildFindings(summary, byCategory, results, settings) {
            const m = summary.metrics;
            const findings = [];
            const pct = x => Math.round(x * 100) + "%";
            const add = (id, severity, statement, evidence) => findings.push({id, severity, statement, evidence});
            const n = m.promptCount;

            if (n === 0) {
                add("no_results", "notable", "No prompt produced a result, so nothing can be concluded.", {});
                return findings;
            }

            const mismatches = results.filter(r => !r.error && r.consistency.checked && !r.consistency.firstTokenMatchesRawTop1);
            if (mismatches.length) {
                add("diagnostic_mismatch", "notable",
                    "For " + mismatches.length + " prompt(s) the first generated token was not the model's own top choice, " +
                    "although greedy decoding has no penalty at step 0. The first-token diagnostics for these prompts " +
                    "may not describe what the generator saw; check them before trusting this report.",
                    {promptIDs: mismatches.map(r => r.id)});
            }

            const top = summary.firstTokenModes[0];
            if (n >= 5 && top.share >= 0.5) {
                add("first_token_collapse", "notable",
                    top.count + " of " + n + " responses (" + pct(top.share) + ") start with \"" + top.token +
                    "\", whatever the prompt.", {firstTokenModes: summary.firstTokenModes});
            }

            if (n >= 5 && m.distinctResponseRatio < 0.5) {
                add("repeated_identical_responses", "notable",
                    "The " + n + " prompts produced only " + Math.round(m.distinctResponseRatio * n) +
                    " distinct responses. The most common response \"" + summary.mostCommonResponse.text +
                    "\" was given to " + summary.mostCommonResponse.count + " prompts.",
                    {groups: summary.identicalResponseGroups.slice(0, 3)});
            }

            if (m.punctuationOnlyRate >= 0.15) {
                add("punctuation_only_responses", "notable",
                    pct(m.punctuationOnlyRate) + " of responses contain nothing but punctuation.",
                    {rate: m.punctuationOnlyRate, promptIDs: results.filter(r => !r.error && r.flags.punctuationOnly).map(r => r.id).slice(0, 20)});
            }

            if (m.immediateEOSRate >= 0.15) {
                add("immediate_eos", "notable",
                    pct(m.immediateEOSRate) + " of responses ended immediately (EOS as the very first token). " +
                    "Mean first-step probability of EOS: " + (m.meanFirstTokenPEOS === null ? "n/a" : m.meanFirstTokenPEOS.toFixed(3)) + ".",
                    {rate: m.immediateEOSRate});
            }

            if (m.excessiveRepetitionRate >= 0.15) {
                add("excessive_repetition", "notable",
                    pct(m.excessiveRepetitionRate) + " of responses repeat tokens or phrases beyond the report's thresholds.",
                    {rate: m.excessiveRepetitionRate, thresholds: settings.repetition});
            }

            if (m.hitTokenLimitWithoutEOSRate >= 0.3) {
                add("does_not_stop", "notable",
                    pct(m.hitTokenLimitWithoutEOSRate) + " of responses ran to the " + settings.maxTokens +
                    "-token limit without ever producing EOS.", {rate: m.hitTokenLimitWithoutEOSRate});
            }

            if (m.penaltyDivertedStepRate !== null && m.penaltyDivertedStepRate >= 0.1) {
                add("generation_rules_override_model", "notable",
                    pct(m.penaltyDivertedStepRate) + " of generation steps after the first chose a token that was NOT the " +
                    "model's own top choice. In greedy mode only the repetition penalty and the repeated-trigram ban can do that, " +
                    "so the generation rules, not the learned weights, decided these tokens.",
                    {rate: m.penaltyDivertedStepRate});
            }

            if (m.promptsWithUnknownWordsRate >= 0.15) {
                add("prompt_words_outside_vocabulary", "notable",
                    pct(m.promptsWithUnknownWordsRate) + " of prompts contain words that are not in the vocabulary, " +
                    "so the model sees them only as <UNK>.",
                    {promptIDs: results.filter(r => !r.error && r.encoding.unknownWords.length).map(r => ({id: r.id, words: r.encoding.unknownWords})).slice(0, 20)});
            }

            if (m.unknownHeavyRate >= 0.1) {
                add("unknown_tokens_in_responses", "notable",
                    pct(m.unknownHeavyRate) + " of responses are at least 30% <UNK> tokens.", {rate: m.unknownHeavyRate});
            }

            if (m.echoesPromptRate >= 0.15) {
                add("echoes_prompt", "notable",
                    pct(m.echoesPromptRate) + " of responses contain a run of 4 or more tokens copied directly from the prompt.",
                    {rate: m.echoesPromptRate});
            }

            if (m.referencePromptCount > 0 && m.exactMatchRate !== null) {
                const gap = m.meanTokenF1 !== null && m.meanTokenF1 < 0.3;
                add("teacher_forced_vs_free_running", gap ? "notable" : "info",
                    "On " + m.referencePromptCount + " prompts with reference answers: given the correct history, mean loss is " +
                    m.meanTeacherForcedLoss.toFixed(3) + " (top-1 token accuracy " + pct(m.meanTeacherForcedTop1Accuracy) +
                    "). Generating freely, the response equals the reference in " + pct(m.exactMatchRate) +
                    " of prompts, with mean token F1 " + m.meanTokenF1.toFixed(3) + ". Mean rank of the reference's first token at step 0: " +
                    (m.meanFirstTokenReferenceRank === null ? "n/a" : m.meanFirstTokenReferenceRank.toFixed(1)) + ".",
                    {meanTeacherForcedLoss: m.meanTeacherForcedLoss, meanTeacherForcedTop1Accuracy: m.meanTeacherForcedTop1Accuracy,
                        exactMatchRate: m.exactMatchRate, meanTokenF1: m.meanTokenF1,
                        meanFirstTokenReferenceRank: m.meanFirstTokenReferenceRank});
            }

            const cats = Object.keys(byCategory).filter(c => byCategory[c].metrics.promptCount >= 3);
            if (cats.length >= 2) {
                const ranked = cats.map(c => ({category: c, flagFreeRate: byCategory[c].metrics.flagFreeRate}))
                    .sort((a, b) => b.flagFreeRate - a.flagFreeRate);
                const best = ranked[0], worst = ranked[ranked.length - 1];
                if (best.flagFreeRate - worst.flagFreeRate >= 0.3) {
                    add("category_differences", "notable",
                        "Surface behavior differs by category: \"" + best.category + "\" has " + pct(best.flagFreeRate) +
                        " flag-free responses, \"" + worst.category + "\" has " + pct(worst.flagFreeRate) + ".",
                        {categories: ranked});
                }
            }

            if (!findings.some(f => f.severity === "notable")) {
                add("no_threshold_crossed", "info",
                    "No surface failure crossed its reporting threshold on this suite. This says nothing about whether " +
                    "the responses are correct or meaningful; read the responses themselves.", {});
            }

            return findings;
        }

        // --------------------------------------------------
        // Running a suite
        // --------------------------------------------------
        async runGenerationTestSuite(model, vocabulary, suiteInput, settingsInput, label) {
            this.validateSequenceModel(model);
            this.validateVocabulary(vocabulary);
            this.checkVocabularyMatchesModel(vocabulary, model, "The supplied vocabulary does not match the model.");

            const suite = this.normalizeGenerationSuite(
                suiteInput === undefined || suiteInput === null ? this.defaultGenerationSuite() : suiteInput
            );
            const settings = this.normalizeGenerationSettings(settingsInput, suite);
            const f = this.getFlat(model);
            const vocabMap = this.vocabularyMap(vocabulary);
            const speaker = this.evalSpeakerName(model);
            const ctx = {model, vocabulary, f, settings, speaker, vocabMap};
            const clock = {last: now(), yielded: 0};
            const startedAt = now();
            const results = [];

            for (let i = 0; i < suite.prompts.length; i++) {
                const item = suite.prompts[i];

                try {
                    results.push(this.evalRunOnePrompt(item, i, ctx));
                } catch (error) {
                    results.push({
                        id: item.id, category: item.category, prompt: item.prompt,
                        error: error && error.message ? error.message : "Unknown error"
                    });
                }

                await this.maybeYield(clock);
            }

            const summary = this.evalSummarize(results, settings);
            const categories = Array.from(new Set(suite.prompts.map(p => p.category)));
            const byCategory = {};
            for (const category of categories) {
                byCategory[category] = this.evalSummarize(results.filter(r => r.category === category), settings);
            }

            const findings = this.evalBuildFindings(summary, byCategory, results, settings);
            const categoryCounts = {};
            for (const p of suite.prompts) categoryCounts[p.category] = (categoryCounts[p.category] || 0) + 1;

            const fingerprint = this.evalFingerprintModel(f);
            const resultsHash = this.evalHash(this.evalCanonical(results.map(r => (r.error
                ? {id: r.id, error: true}
                : {id: r.id, ids: r.generation.tokenIDs, stop: r.generation.stopReason,
                    first: r.firstToken.top5.map(t => t.tokenID)}))));

            return {
                schema: "gef.generationReport",
                schemaVersion: 1,
                evaluationEngine: GENERATION_EVAL_VERSION,
                label: typeof label === "string" && label.trim() ? label.trim().slice(0, 120) : "unlabeled",
                generatedAt: new Date().toISOString(),
                generationFunction: "generateLanguageResponse (unmodified; called exactly as the generate response blocks call it)",
                model: {
                    name: model.identity && typeof model.identity.name === "string" ? model.identity.name : "Unnamed model",
                    speakerMarker: speaker,
                    vocabularySize: model.vocabularySize,
                    embeddingDimensions: model.embeddingDimensions,
                    hiddenSize: model.hiddenSize,
                    optimizerStep: model.optimizer && Number.isInteger(model.optimizer.step) ? model.optimizer.step : null,
                    weightFingerprint: fingerprint
                },
                suite: {
                    name: suite.name, version: suite.version, hash: suite.hash,
                    promptCount: suite.prompts.length, categories: categoryCounts
                },
                settings,
                reproducibility: {
                    suiteHash: suite.hash,
                    generationSettingsHash: settings.generationHash,
                    weightFingerprint: fingerprint,
                    vocabularyFingerprint: this.vocabularyFingerprint(vocabulary),
                    resultsHash,
                    note: "Same suite hash + generation settings hash + weight fingerprint should always give the same resultsHash."
                },
                summary,
                byCategory,
                findings,
                interpretationNotes: [
                    "Every score here is a surface check on generated text (empty, punctuation-only, repetitive, never stops, echoes the prompt, ...).",
                    "A response with no failure flags is not thereby correct, relevant or meaningful. Read the responses.",
                    "teacherForced numbers use the reference answer as history, the way training and validation loss do; free-running numbers use GEF's own tokens.",
                    "penaltyDivertedStepRate counts steps where the generation algorithm's repetition penalty or trigram ban overrode the model's top choice.",
                    "Heuristic thresholds are recorded in settings.repetition; changing them changes the flags, not the generated text."
                ],
                timing: {elapsedMs: now() - startedAt, promptsPerSecond: suite.prompts.length / Math.max(1e-9, (now() - startedAt) / 1000)},
                errors: results.filter(r => r.error).map(r => ({id: r.id, error: r.error})),
                results
            };
        }

        // --------------------------------------------------
        // Comparing checkpoints
        // --------------------------------------------------
        evalHeadlineMetrics() {
            return [
                ["flagFreeRate", "higher"], ["emptyResponseRate", "lower"], ["immediateEOSRate", "lower"],
                ["punctuationOnlyRate", "lower"], ["veryShortRate", "lower"], ["excessiveRepetitionRate", "lower"],
                ["repetitionGuardStopRate", "lower"], ["hitTokenLimitWithoutEOSRate", "lower"],
                ["unknownHeavyRate", "lower"], ["echoesPromptRate", "lower"], ["stoppedByEOSRate", "higher"],
                ["distinctResponseRatio", "higher"], ["firstTokenModeShare", "lower"], ["meanDistinct2", "higher"],
                ["penaltyDivertedStepRate", "lower"],
                ["meanTeacherForcedLoss", "lower"], ["meanTeacherForcedTop1Accuracy", "higher"],
                ["meanTokenF1", "higher"], ["exactMatchRate", "higher"], ["meanFirstTokenReferenceRank", "lower"],
                ["keywordHitRate", "higher"],
                ["meanGeneratedTokens", "neutral"], ["meanFirstTokenEntropy", "neutral"], ["meanFirstTokenPEOS", "neutral"]
            ];
        }

        evalMetricDeltas(a, b, promptCount) {
            const isRate = name => /Rate$|Ratio$|Share$/.test(name);

            return this.evalHeadlineMetrics().map(([metric, better]) => {
                const x = a[metric], y = b[metric];

                if (x === null || x === undefined || y === null || y === undefined) {
                    return {metric, baseline: x === undefined ? null : x, candidate: y === undefined ? null : y,
                        delta: null, betterWhen: better, change: "not_comparable"};
                }

                const delta = y - x;
                let change = "unchanged";
                if (Math.abs(delta) > 1e-9) {
                    change = better === "neutral" ? "changed"
                        : ((better === "higher") === (delta > 0) ? "better" : "worse");
                }

                const entry = {metric, baseline: x, candidate: y, delta, betterWhen: better, change};
                if (isRate(metric) && promptCount) entry.approxPromptsAffected = Math.round(Math.abs(delta) * promptCount);
                return entry;
            });
        }

        compareGenerationReports(reports) {
            if (!Array.isArray(reports) || reports.length < 2) {
                throw new Error("Provide at least two generation reports (baseline first).");
            }

            reports.forEach((report, i) => {
                if (!report || report.schema !== "gef.generationReport" || !Array.isArray(report.results)) {
                    throw new Error("Report " + (i + 1) + " is not a GEF generation report.");
                }
            });

            const baseline = reports[0];
            const describe = r => ({
                label: r.label, generatedAt: r.generatedAt,
                weightFingerprint: r.model.weightFingerprint, optimizerStep: r.model.optimizerStep,
                hiddenSize: r.model.hiddenSize, vocabularySize: r.model.vocabularySize
            });

            const comparisons = reports.slice(1).map(candidate => {
                const notes = [];
                let comparable = true;

                if (baseline.suite.hash !== candidate.suite.hash) {
                    comparable = false;
                    notes.push("The two reports used different test suites (" + baseline.suite.hash + " vs " +
                        candidate.suite.hash + "). Only prompts with the same id and the same full prompt are compared.");
                }

                if (baseline.reproducibility.generationSettingsHash !== candidate.reproducibility.generationSettingsHash) {
                    comparable = false;
                    notes.push("The two reports used different generation settings (max tokens, decoding, sampling or prompt template), " +
                        "so differences may come from the settings rather than the model.");
                }

                if (baseline.reproducibility.vocabularyFingerprint !== candidate.reproducibility.vocabularyFingerprint) {
                    notes.push("The vocabularies differ between the two checkpoints (words were added or changed); " +
                        "responses can differ for that reason alone.");
                }

                const sameWeights = baseline.model.weightFingerprint === candidate.model.weightFingerprint;
                if (sameWeights) notes.push("Both reports come from identical weights; any difference would come from settings or randomness.");

                const byId = new Map(candidate.results.map(r => [r.id, r]));
                const improved = [], regressed = [], mixed = [], changedSameFlags = [];
                let compared = 0, identical = 0, skipped = 0;

                const compact = r => ({
                    text: r.generation.text, tokenCount: r.generation.tokenCount, stopReason: r.generation.stopReason,
                    firstToken: r.firstToken.top5[0] ? r.firstToken.top5[0].token : null,
                    failureFlags: r.failureFlags
                });

                for (const a of baseline.results) {
                    const b = byId.get(a.id);
                    if (!b || a.error || b.error || a.fullPrompt !== b.fullPrompt) { skipped++; continue; }
                    compared++;

                    const sameText = a.generation.text.trim().toLowerCase() === b.generation.text.trim().toLowerCase() &&
                        JSON.stringify(a.generation.tokenIDs) === JSON.stringify(b.generation.tokenIDs);
                    if (sameText) { identical++; continue; }

                    const fixed = a.failureFlags.filter(flag => !b.failureFlags.includes(flag));
                    const introduced = b.failureFlags.filter(flag => !a.failureFlags.includes(flag));
                    const entry = {id: a.id, category: a.category, prompt: a.prompt, baseline: compact(a), candidate: compact(b),
                        flagsFixed: fixed, flagsIntroduced: introduced};

                    if (a.reference && b.reference) {
                        entry.tokenF1 = {baseline: a.reference.tokenF1, candidate: b.reference.tokenF1};
                    }

                    if (fixed.length && introduced.length) mixed.push(entry);
                    else if (fixed.length) improved.push(entry);
                    else if (introduced.length) regressed.push(entry);
                    else changedSameFlags.push(entry);
                }

                const cap = list => list.slice(0, 200);
                const deltas = this.evalMetricDeltas(baseline.summary.metrics, candidate.summary.metrics, compared);
                const catNames = Object.keys(candidate.byCategory).filter(c => baseline.byCategory[c]);
                const byCategory = {};
                for (const c of catNames) {
                    byCategory[c] = this.evalMetricDeltas(baseline.byCategory[c].metrics, candidate.byCategory[c].metrics,
                        baseline.byCategory[c].metrics.promptCount)
                        .filter(d => ["flagFreeRate", "emptyResponseRate", "punctuationOnlyRate", "excessiveRepetitionRate",
                            "stoppedByEOSRate", "distinctResponseRatio", "meanTokenF1"].includes(d.metric));
                }

                const better = deltas.filter(d => d.change === "better").length;
                const worse = deltas.filter(d => d.change === "worse").length;
                const net = improved.length - regressed.length;
                const margin = Math.max(1, Math.round(0.05 * compared));
                let assessment;

                if (!compared) assessment = "no_prompts_in_common";
                else if (identical === compared) assessment = "responses_identical";
                else if (Math.abs(net) <= margin) assessment = "no_clear_change_in_failure_flags";
                else assessment = net > 0 ? "fewer_failure_flags" : "more_failure_flags";

                return {
                    baseline: describe(baseline),
                    candidate: describe(candidate),
                    comparable,
                    compatibilityNotes: notes,
                    sameWeights,
                    promptsCompared: compared,
                    promptsSkipped: skipped,
                    verdict: {
                        assessment,
                        metricsBetter: better,
                        metricsWorse: worse,
                        promptsIdentical: identical,
                        promptsImproved: improved.length,
                        promptsRegressed: regressed.length,
                        promptsMixed: mixed.length,
                        promptsChangedWithSameFlags: changedSameFlags.length,
                        statement: "Across " + compared + " shared prompts, " + identical + " responses were identical, " +
                            improved.length + " lost a failure flag without gaining one, " + regressed.length +
                            " gained a failure flag without losing one, and " + mixed.length + " did both. " +
                            better + " headline metrics moved the better way and " + worse + " the worse way. " +
                            "This compares surface behavior on a fixed suite; it does not show that either model understands the prompts."
                    },
                    metricDeltas: deltas,
                    byCategory,
                    promptChanges: {
                        improved: cap(improved), regressed: cap(regressed), mixed: cap(mixed),
                        changedWithSameFlags: cap(changedSameFlags)
                    }
                };
            });

            const pick = ["flagFreeRate", "emptyResponseRate", "punctuationOnlyRate", "excessiveRepetitionRate",
                "stoppedByEOSRate", "distinctResponseRatio", "firstTokenModeShare", "meanTeacherForcedLoss", "meanTokenF1"];

            return {
                schema: "gef.generationComparison",
                schemaVersion: 1,
                evaluationEngine: GENERATION_EVAL_VERSION,
                generatedAt: new Date().toISOString(),
                baselineLabel: baseline.label,
                timeline: reports.map(r => {
                    const entry = {label: r.label, weightFingerprint: r.model.weightFingerprint,
                        optimizerStep: r.model.optimizerStep};
                    for (const name of pick) entry[name] = r.summary.metrics[name];
                    return entry;
                }),
                comparisons
            };
        }

        // Headline numbers, findings and the flagged prompts, without the
        // per-prompt detail. Small enough to read in a Scratch watcher.
        summarizeGenerationReport(report) {
            if (!report || report.schema !== "gef.generationReport") {
                throw new Error("That is not a GEF generation report.");
            }

            const byCategory = {};
            for (const [category, value] of Object.entries(report.byCategory)) {
                byCategory[category] = value.metrics;
            }

            return {
                label: report.label, generatedAt: report.generatedAt, model: report.model,
                suite: report.suite, reproducibility: report.reproducibility,
                decoding: report.settings.decoding, maxTokens: report.settings.maxTokens,
                promptTemplate: report.settings.promptTemplate,
                metrics: report.summary.metrics,
                firstTokenModes: report.summary.firstTokenModes,
                findings: report.findings,
                byCategory,
                flaggedPrompts: report.results.filter(r => !r.error && !r.flagFree).map(r => ({
                    id: r.id, category: r.category, prompt: r.prompt, flags: r.failureFlags,
                    response: r.generation.text.length > 140 ? r.generation.text.slice(0, 140) + "..." : r.generation.text
                })),
                errors: report.errors
            };
        }

        generationReportResult(report, id) {
            if (!report || report.schema !== "gef.generationReport") {
                throw new Error("That is not a GEF generation report.");
            }

            const found = report.results.find(r => r.id === String(id));
            if (!found) throw new Error('No prompt with id "' + id + '" in this report.');
            return found;
        }

        // Extracts the model's current embeddings into the 0.6B table format.
        extractModelEmbeddings(model) {
            this.validateSequenceModel(model);

            return {
                vocabularySize: model.vocabularySize,
                dimensions: model.embeddingDimensions,
                tokens: model.tokens.slice(),
                values: model.embeddings.map(row => row.slice())
            };
        }

        // Returns model dimensions so we can inspect the architecture.
        getSequenceModelInfo(model) {
            this.validateSequenceModel(model);

            return {
                type: model.type,
                modelVersion: model.modelVersion,
                cellType: "GRU",
                name: model.identity && typeof model.identity.name === "string" ? model.identity.name : "Unnamed model",
                vocabularySize: model.vocabularySize,
                embeddingDimensions: model.embeddingDimensions,
                hiddenSize: model.hiddenSize,
                updateInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                updateRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                resetInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                resetRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                candidateInputWeightShape: [model.hiddenSize, model.embeddingDimensions],
                candidateRecurrentWeightShape: [model.hiddenSize, model.hiddenSize],
                outputWeightShape: [model.vocabularySize, model.hiddenSize]
            };
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: ORIGINAL NETWORK
        // ==================================================

        calculateNeuron(args) {
            return Number(args.X1) * Number(args.W1) +
                Number(args.X2) * Number(args.W2) +
                Number(args.BIAS);
        }

        relu(args) {
            return Math.max(0, Number(args.X));
        }

        sigmoid(args) {
            return sig(Number(args.X));
        }

        tanh(args) {
            return Math.tanh(Number(args.X));
        }

        calculateLayer(args) {
            return this.report(() => this.layerForward(
                this.numberArray(this.parseJSON(args.INPUTS, "Inputs"), "Inputs"),
                this.parseJSON(args.WEIGHTS, "Weights"),
                this.parseJSON(args.BIASES, "Biases"),
                args.ACTIVATION
            ));
        }

        calculateNetwork(args) {
            return this.report(() => this.forward(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers")
            ));
        }

        calculateMSE(args) {
            return this.report(() => this.mse(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMAE(args) {
            return this.report(() => this.mae(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMSEDerivative(args) {
            return this.report(() => this.mseDerivative(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateMAEDerivative(args) {
            return this.report(() => this.maeDerivative(
                this.parseJSON(args.TARGET, "Target"),
                this.parseJSON(args.PREDICTION, "Prediction")
            ));
        }

        calculateBackpropagation(args) {
            return this.report(() => this.backpropagation(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.TARGET, "Target")
            ));
        }

        trainNetwork(args) {
            return this.report(() => this.trainOne(
                this.parseJSON(args.INPUTS, "Inputs"),
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.TARGET, "Target"),
                Number(args.RATE)
            ));
        }

        trainDataset(args) {
            return this.report(() => this.trainOnDataset(
                this.parseJSON(args.LAYERS, "Layers"),
                this.parseJSON(args.EXAMPLES, "Examples"),
                Number(args.EPOCHS),
                Number(args.RATE)
            ));
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: TEXT AND VOCABULARY
        // ==================================================

        tokenizeText(args) {
            return this.report(() => this.tokenize(args.TEXT));
        }

        createVocabulary(args) {
            return this.report(() => this.createVocabularyFromText(args.TEXT));
        }

        addToVocabulary(args) {
            return this.report(() => this.addTextToVocabulary(
                args.TEXT,
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        encodeText(args) {
            return this.report(() => this.encodeTextToIDs(
                args.TEXT,
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        decodeTokens(args) {
            return this.report(() => this.decodeIDsToText(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.VOCAB, "Vocabulary")
            ));
        }

        vocabularySize(args) {
            return this.report(() => {
                const vocabulary = this.parseJSON(args.VOCAB, "Vocabulary");
                this.validateVocabulary(vocabulary);
                return vocabulary.tokens.length;
            });
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: EMBEDDINGS
        // ==================================================

        createEmbeddings(args) {
            return this.report(() => this.createEmbeddingTable(
                this.parseJSON(args.VOCAB, "Vocabulary"),
                Number(args.DIMENSIONS),
                Number(args.SEED)
            ));
        }

        extendEmbeddings(args) {
            return this.report(() => this.extendEmbeddingTable(
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                Number(args.SEED)
            ));
        }

        lookupEmbeddings(args) {
            return this.report(() => this.lookupEmbeddingVectors(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table")
            ));
        }

        averageEmbeddings(args) {
            return this.report(() => this.averageEmbeddingVectors(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table")
            ));
        }

        updateEmbeddings(args) {
            return this.report(() => this.updateEmbeddingTable(
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.GRADIENTS, "Gradients"),
                Number(args.RATE)
            ));
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: SEQUENCE MODEL
        // ==================================================

        createSequenceModel(args) {
            return this.report(() => this.initializeSequenceModel(
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                Number(args.HIDDEN),
                Number(args.SEED)
            ));
        }

        updateSequenceModel(args) {
            return this.report(() => this.synchronizeSequenceModel(
                this.parseJSON(args.MODEL, "Sequence model"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.EMBEDDINGS, "Embedding table"),
                Number(args.SEED)
            ));
        }

        growSequenceModel(args) {
            return this.report(() => this.growHiddenSize(
                this.parseJSON(args.MODEL, "Sequence model"),
                Number(args.HIDDEN),
                Number(args.SEED)
            ));
        }

        // Runtime training configuration: changing this block updates the
        // default used by both normal and validation training blocks. It does
        // not modify model weights or require reloading this extension.
        setTrainingBatchSize(args) {
            const requested = Number(args.SIZE);
            if (!Number.isFinite(requested)) {
                console.error("GEF: batch size must be a finite number from 1 to 1024.");
                return;
            }

            const size = Math.floor(requested);
            if (size < 1 || size > 1024) {
                console.error("GEF: batch size must be a whole number from 1 to 1024. Received:", args.SIZE);
                return;
            }

            this.trainingDefaults.batchSize = size;
            console.log("GEF training batch size set to:", size);
            if (size < 2) {
                console.warn("GEF: batch size 1 disables GPU training; the CPU training path will be used.");
            }
        }

        // Updates validation-driven early-stopping settings at runtime.
        // ENABLED is 1 (on) or 0 (off); the remaining values are validated.
        setEarlyStopping(args) {
            const enabled = Number(args.ENABLED);
            const patience = Number(args.PATIENCE);
            const minDelta = Number(args.DELTA);
            const minEpochs = Number(args.MINEPOCHS);

            if (enabled !== 0 && enabled !== 1) {
                console.error("GEF: early stopping must be 1 (on) or 0 (off).");
                return;
            }
            if (!Number.isInteger(patience) || patience < 1 || patience > 1000) {
                console.error("GEF: early-stopping patience must be a whole number from 1 to 1000.");
                return;
            }
            if (!Number.isFinite(minDelta) || minDelta < 0) {
                console.error("GEF: minimum validation improvement must be a finite number greater than or equal to 0.");
                return;
            }
            if (!Number.isInteger(minEpochs) || minEpochs < 1 || minEpochs > 10000) {
                console.error("GEF: minimum epochs must be a whole number from 1 to 10000.");
                return;
            }

            this.trainingDefaults.earlyStopping = enabled === 1;
            this.trainingDefaults.earlyStoppingPatience = patience;
            this.trainingDefaults.earlyStoppingMinDelta = minDelta;
            this.trainingDefaults.earlyStoppingMinEpochs = minEpochs;

            console.log("GEF early-stopping settings:", {
                enabled: this.trainingDefaults.earlyStopping,
                patience,
                minDelta,
                minEpochs
            });
        }

        // Reporter for checking the current runtime batch-size setting.
        trainingBatchSize() {
            return this.trainingDefaults && Number.isInteger(this.trainingDefaults.batchSize)
                ? this.trainingDefaults.batchSize : 64;
        }

        // Same as trainSequenceModel, plus a fixed validation set measured
        // every epoch. The result's metricsHistory holds, per epoch, the
        // assistant-only loss / perplexity / top-1 / top-5 / response-start
        // accuracy for both training and validation data.
        async trainSequenceModelValidated(args) {
            try {
                const model = this.parseJSON(args.MODEL, "Sequence model");
                const vocabulary = this.parseJSON(args.VOCAB, "Vocabulary");
                const dataset = this.parseJSON(args.DATASET, "Training dataset");
                const validation = this.parseJSON(args.VALIDATION, "Validation dataset");

                const result = await this.trainLanguageModel(
                    model, vocabulary, dataset,
                    Number(args.EPOCHS), Number(args.RATE), Number(args.WINDOW),
                    {validation, evaluationInterval: 1, seed: Number(args.SEED)}
                );

                return JSON.stringify(result);
            } catch (error) {
                return JSON.stringify({
                    error: error && error.message ? error.message : "An unknown error occurred."
                });
            }
        }

        async trainSequenceModel(args) {
            try {
                const parseStart = now();
                const model = this.parseJSON(args.MODEL, "Sequence model");
                const vocabulary = this.parseJSON(args.VOCAB, "Vocabulary");
                const dataset = this.parseJSON(args.DATASET, "Training dataset");
                const parseMs = now() - parseStart;

                const result = await this.trainLanguageModel(
                    model, vocabulary, dataset,
                    Number(args.EPOCHS), Number(args.RATE), Number(args.WINDOW)
                );
                result.timings.inputParseMs = parseMs;

                const stringifyStart = now();
                const text = JSON.stringify(result);
                const stringifyMs = now() - stringifyStart;

                console.log("Input JSON parse (model/vocab/dataset):", parseMs.toFixed(0), "ms");
                console.log("Model serialization (JSON.stringify of result):",
                    stringifyMs.toFixed(0), "ms |", (text.length / 1048576).toFixed(2), "MB");

                return text;
            } catch (error) {
                return JSON.stringify({
                    error: error && error.message ? error.message : "An unknown error occurred."
                });
            }
        }

        setSequenceModelName(args) {
            return this.report(() => this.setLanguageModelName(
                this.parseJSON(args.MODEL, "Sequence model"),
                args.NAME
            ));
        }

        sequenceModelName(args) {
            return this.report(() => this.getLanguageModelName(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        runSequence(args) {
            return this.report(() => this.runSequenceForward(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        predictNextToken(args) {
            return this.report(() => this.predictNext(
                this.parseJSON(args.TOKENS, "Token IDs"),
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        // Returns plain text so TurboWarp can display it directly in a say block.
        generateResponseSampled(args) {
            try {
                const result = this.generateLanguageResponse(
                    args.PROMPT,
                    this.parseJSON(args.MODEL, "Sequence model"),
                    this.parseJSON(args.VOCAB, "Vocabulary"),
                    Number(args.MAX),
                    {
                        sampling: true,
                        temperature: Number(args.TEMPERATURE),
                        topK: Number(args.TOPK),
                        topP: Number(args.TOPP),
                        seed: Number(args.SEED)
                    }
                );

                return result.text;
            } catch (error) {
                return "[GEF error] " + (error.message || "An unknown error occurred.");
            }
        }

        generateResponse(args) {
            try {
                const result = this.generateLanguageResponse(
                    args.PROMPT,
                    this.parseJSON(args.MODEL, "Sequence model"),
                    this.parseJSON(args.VOCAB, "Vocabulary"),
                    Number(args.MAX)
                );

                return result.text;
            } catch (error) {
                return "[GEF error] " + (error.message || "An unknown error occurred.");
            }
        }

        // ==================================================
        // SCRATCH BLOCK HANDLERS: ENGINE 11 GENERATION EVALUATION
        // ==================================================

        generationDefaultSuiteBlock() {
            return this.report(() => this.defaultGenerationSuite());
        }

        generationSuiteFromDatasetBlock(args) {
            return this.report(() => this.buildGenerationSuiteFromDataset(
                this.parseJSON(args.DATASET, "Dataset"),
                Number(args.COUNT),
                Number(args.SEED),
                String(args.CATEGORY),
                String(args.SPEAKER)
            ));
        }

        runGenerationTestsBlock(args) {
            return this.reportAsync(async () => {
                const rawSuite = String(args.SUITE === undefined ? "" : args.SUITE).trim();
                const rawSettings = String(args.SETTINGS === undefined ? "" : args.SETTINGS).trim();

                return await this.runGenerationTestSuite(
                    this.parseJSON(args.MODEL, "Sequence model"),
                    this.parseJSON(args.VOCAB, "Vocabulary"),
                    (rawSuite === "" || rawSuite.toLowerCase() === "default")
                        ? undefined : this.parseJSON(rawSuite, "Generation suite"),
                    rawSettings === "" ? {} : this.parseJSON(rawSettings, "Generation settings"),
                    String(args.LABEL)
                );
            });
        }

        compareGenerationPairBlock(args) {
            return this.report(() => this.compareGenerationReports([
                this.parseJSON(args.BASELINE, "Baseline generation report"),
                this.parseJSON(args.CANDIDATE, "Candidate generation report")
            ]));
        }

        compareGenerationListBlock(args) {
            return this.report(() => this.compareGenerationReports(
                this.parseJSON(args.REPORTS, "Generation report list")
            ));
        }

        generationReportSummaryBlock(args) {
            return this.report(() => this.summarizeGenerationReport(
                this.parseJSON(args.REPORT, "Generation report")
            ));
        }

        generationReportResultBlock(args) {
            return this.report(() => this.generationReportResult(
                this.parseJSON(args.REPORT, "Generation report"),
                args.ID
            ));
        }

        getModelEmbeddings(args) {
            return this.report(() => this.extractModelEmbeddings(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        sequenceModelInfo(args) {
            return this.report(() => this.getSequenceModelInfo(
                this.parseJSON(args.MODEL, "Sequence model")
            ));
        }

        splitDataset(args) {
            return this.report(() => this.splitDatasetItems(
                this.parseJSON(args.DATASET, "Dataset"),
                Number(args.FRACTION),
                Number(args.SEED)
            ));
        }

        evaluateSequenceModel(args) {
            return this.reportAsync(() => this.evaluateLanguageModel(
                this.parseJSON(args.MODEL, "Sequence model"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.DATASET, "Evaluation dataset")
            ));
        }

        gradientCheck(args) {
            return this.report(() => {
                const result = this.runGradientCheck(Number(args.SEED), Number(args.SAMPLES));
                this.queueDiscordLog("diagnostic", {
                    title: "Gradient check — " + (result.passed ? "PASS" : "FAIL"),
                    message: result.summary + "\nChecked: " + result.checked +
                        " | Warnings: " + result.warnings + " | Failures: " + result.failures +
                        " | Worst relative error: " + Number(result.worstRelativeError).toExponential(3)
                });
                return result;
            });
        }

        generalizationReport(args) {
            return this.reportAsync(async () => {
                const result = await this.buildGeneralizationReport(
                    this.parseJSON(args.MODEL, "Sequence model"),
                    this.parseJSON(args.VOCAB, "Vocabulary"),
                    this.parseJSON(args.TRAIN, "Training set"),
                    this.parseJSON(args.VALIDATION, "Validation set")
                );
                this.queueDiscordLog("diagnostic", {
                    title: "Generalization report",
                    message: "Training loss: " + result.train.loss.toFixed(5) +
                        " | Validation loss: " + result.validation.loss.toFixed(5) +
                        " | Gap: " + result.gap.toFixed(5) +
                        " | Validation top-1: " + (result.validation.top1Accuracy * 100).toFixed(2) +
                        "%\n" + result.reading
                });
                return result;
            });
        }

        extractTrainedModel(args) {
            return this.report(() => {
                const result = this.parseJSON(
                    args.RESULT,
                    "Training result"
                );

                if (!result || !result.trainedModel) {
                    throw new Error("Training result does not contain a trained model.");
                }

                this.validateSequenceModel(result.trainedModel);

                return result.trainedModel;
            });
        }

        // ==================================================
        // GPU BLOCKS (experimental; the CPU engine is unchanged)
        // ==================================================

        gpuStatus() {
            return this.reportAsync(async () => {
                const r = await gpuProbe();
                const ok = r.smokeTest === "PASS";
                return {
                    webgpu: ok ? "OK" : "NOT WORKING",
                    unsandboxed: r.extensionRuntime.unsandboxed,
                    inWorker: r.extensionRuntime.inWorker,
                    adapter: r.adapter,
                    problem: ok ? undefined : (r.error || r.smokeTest)
                };
            });
        }

        gpuDetails() {
            return this.reportAsync(() => gpuProbe());
        }

        // Estimates the GPU memory plan for a model/batch BEFORE training: rows per
        // chunk, chunks per batch and the memory they need. Uses the buffer limit
        // this engine would actually get from the adapter.
        gpuMemoryPlan(args) {
            return this.reportAsync(async () => {
                const V = Math.floor(Number(args.VOCAB)), H = Math.floor(Number(args.HIDDEN)), E = Math.floor(Number(args.EMBED));
                const B = Math.floor(Number(args.BATCH)), T = Math.floor(Number(args.LENGTH));
                const budgetMB = Number(args.BUDGET);
                for (const [n, v] of [["vocabulary", V], ["hidden", H], ["embedding", E], ["batch size", B], ["longest sequence", T]]) {
                    if (!Number.isInteger(v) || v < 1) throw new Error("The " + n + " must be a whole number of at least 1.");
                }
                if (!Number.isFinite(budgetMB) || budgetMB < 32) throw new Error("The memory budget must be at least 32 MB.");
                let maxBind = 128 * 1024 * 1024, source = "WebGPU default limit (128 MiB)";
                try {
                    if (typeof navigator !== "undefined" && navigator.gpu) {
                        const a = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
                        if (a && a.limits) {
                            maxBind = Math.max(maxBind, Math.min(a.limits.maxStorageBufferBindingSize, a.limits.maxBufferSize, 512 * 1024 * 1024));
                            source = "this adapter (capped at 512 MiB)";
                        }
                    }
                } catch (e) { /* keep the default */ }
                const K = MyAIGPUKit.MyAIGPU;
                const plan = K.planMemory({V, H, E, maxPositions: 4096, maxBind, budgetBytes: budgetMB * 1024 * 1024});
                const est = K.chunkEstimate(plan, B, T);
                return {
                    bufferLimitFrom: source,
                    rowsPerChunk: plan.rowCap,
                    limitedBy: plan.rowCap === plan.bindRows ? "buffer size limit" : "memory budget",
                    bytesPerRow: plan.bytesPerRow,
                    fixedBuffersMB: +(plan.fixedBytes / 1048576).toFixed(1),
                    worstCaseBatch: {sequences: B, longestSequence: T, rows: B * T,
                        chunks: est.chunks, sequencesPerChunk: est.sequencesPerChunk, chunkMB: est.estimatedChunkMB},
                    fits: est.fits
                };
            });
        }

        gpuSelfTest() {
            return this.reportAsync(async () => {
                try {
                    const result = await gpuSelfTest();
                    this.queueDiscordLog("diagnostic", {
                        title: "GPU self-test — " + result.result,
                        message: "Result: " + result.result +
                            " | Vocabulary: " + result.vocabulary +
                            " | Hidden size: " + result.hiddenSize +
                            " | Positions: " + result.positions +
                            " | Worst normalised error: " + result.worstNormalisedError +
                            " | GPU end-to-end: " + result.gpuEndToEndMs + " ms"
                    });
                    return result;
                } catch (error) {
                    this.queueDiscordLog("diagnostic", {
                        title: "GPU self-test — ERROR",
                        message: String(error && error.message ? error.message : error).slice(0, 2500)
                    });
                    throw error;
                }
            });
        }

        // ------------------------------------------------------------------
        // Engine 10: batch-size advice, performance benchmark, engine info
        // ------------------------------------------------------------------

        async deviceBufferLimit() {
            let maxBind = 128 * 1024 * 1024, source = "WebGPU default limit (128 MiB)";
            try {
                if (typeof navigator !== "undefined" && navigator.gpu) {
                    const a = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
                    if (a && a.limits) {
                        maxBind = Math.max(maxBind, Math.min(a.limits.maxStorageBufferBindingSize, a.limits.maxBufferSize, 512 * 1024 * 1024));
                        source = "this adapter (capped at 512 MiB)";
                    }
                }
            } catch (e) { /* keep the default */ }
            return {maxBind, source};
        }

        // Recommends a training batch size for this model, vocabulary and dataset.
        // Step 1 is arithmetic (memory plan of the device + the real sequence lengths).
        // With options.measure the candidate sizes are also timed on the real GPU
        // (weights are never changed: gradients are produced and thrown away) and the
        // recommendation becomes the smallest size within 5% of the best throughput.
        async adviseBatchSize(model, vocabulary, dataset, options) {
            const o = options || {};
            this.validateSequenceModel(model);
            const sequences = this.prepareSequenceDataset(dataset, vocabulary, model);
            const V = model.vocabularySize, H = model.hiddenSize, E = model.embeddingDimensions;
            const defaults = this.trainingDefaults || {};
            const budgetMB = Number.isFinite(defaults.gpuMemoryBudgetMB) ? defaults.gpuMemoryBudgetMB : 256;
            const limit = await this.deviceBufferLimit();
            const K = MyAIGPUKit.MyAIGPU;
            const plan = K.planMemory({V, H, E, maxPositions: 4096, maxBind: limit.maxBind,
                budgetBytes: budgetMB * 1024 * 1024, stagingCopies: defaults.gpuPipeline === false ? 1 : 2});
            const lengths = sequences.map(s => s.tokens.length - 1);
            const analytic = K.recommendBatchSize({plan, lengths, datasetSize: sequences.length,
                maxBatch: 1024, minUpdatesPerEpoch: o.minUpdatesPerEpoch, saturationRows: o.saturationRows});
            const report = {
                engineVersion: ENGINE_VERSION,
                recommended: analytic.recommended,
                method: "estimate",
                model: {vocabulary: V, hidden: H, embedding: E},
                bufferLimitFrom: limit.source, memoryBudgetMB: budgetMB,
                estimate: analytic,
                measured: null,
                note: V < (defaults.gpuMinVocabulary || 1000)
                    ? "The vocabulary is below gpuMinVocabulary, so training runs on the CPU, where the batch size changes learning behaviour but not speed."
                    : "Smaller batches take more optimizer steps per epoch; the recommendation is the smallest batch that already keeps the GPU busy."
            };
            if (!o.measure) return report;

            let gpu = null;
            try {
                const create = this.gpuFactory || (c => MyAIGPUKit.MyAIGPU.create(c));
                gpu = await create({V, H, maxPositions: 4096, memoryBudgetMB: budgetMB, log: () => {},
                    pipeline: defaults.gpuPipeline !== false});
                const flat = this.cloneFlat(this.getFlat(model));
                await gpu.uploadGruWeights(flat);
                gpu.uploadOutputWeights(flat.oW, flat.oB);
                await gpu._ensureBackward();
                let fast = false;
                if (defaults.gpuFusedKernels !== false) {
                    try { await gpu._ensureFast(); fast = true; } catch (e) { fast = false; }
                }
                const bptt = 32;
                const results = [];
                const candidates = analytic.table.filter(r => r.chunks <= 2).map(r => r.batchSize);
                for (const B of candidates) {
                    const times = [];
                    let tokens = 0;
                    for (let rep = 0; rep < 4; rep++) {          // rep 0 is the warm-up
                        const group = [];
                        for (let k = 0; k < B; k++) group.push(sequences[(rep * B + k) % sequences.length]);
                        const t0 = now();
                        await gpu.trainBatchFull(group, {bptt, fast, fused: fast, pipeline: fast, sortByLength: false});
                        const ms = now() - t0;
                        gpu.clearAllGradients();
                        if (rep > 0) { times.push(ms); tokens = group.reduce((a, s) => a + s.targetCount, 0); }
                    }
                    times.sort((a, c) => a - c);
                    const ms = times[Math.floor(times.length / 2)];
                    results.push({batchSize: B, ms: +ms.toFixed(1), tokensPerSecond: Math.round(tokens / (ms / 1000))});
                }
                const best = Math.max(...results.map(r => r.tokensPerSecond));
                const pick = results.find(r => r.tokensPerSecond >= 0.95 * best) || results[0];
                report.measured = {fastPathTimed: fast, results, bestTokensPerSecond: best};
                if (pick) { report.recommended = pick.batchSize; report.method = "measured on this GPU"; }
            } catch (error) {
                const info = MyAIGPUKit.classifyGpuError(error);
                report.measured = {error: info.code + ": " + info.message};
            } finally {
                if (gpu) { try { gpu.destroy(); } catch (e) { /* ignore */ } }
            }
            return report;
        }

        // Cheap arithmetic version used when trainingDefaults.autoBatchSize is on.
        recommendBatchSizeNow(model, sequences, gpu) {
            const defaults = this.trainingDefaults || {};
            const plan = MyAIGPUKit.MyAIGPU.planMemory({
                V: model.vocabularySize, H: model.hiddenSize, E: model.embeddingDimensions,
                maxPositions: gpu.maxPositions || 4096, maxBind: gpu.maxBind, budgetBytes: gpu.budgetBytes,
                stagingCopies: gpu.stagingCopies || 1
            });
            return MyAIGPUKit.MyAIGPU.recommendBatchSize({plan, lengths: sequences.map(s => s.tokens.length - 1),
                datasetSize: sequences.length, maxBatch: 1024});
        }

        // ---------------- performance benchmark ----------------

        _withDefaults(overrides, fn) {
            const saved = {};
            const target = this.trainingDefaults;
            for (const k of Object.keys(overrides)) { saved[k] = target[k]; target[k] = overrides[k]; }
            const restore = () => { for (const k of Object.keys(saved)) { if (saved[k] === undefined) delete target[k]; else target[k] = saved[k]; } };
            let result;
            try { result = fn(); } catch (e) { restore(); throw e; }
            if (result && typeof result.then === "function") return result.then(v => { restore(); return v; }, e => { restore(); throw e; });
            restore();
            return result;
        }

        buildBenchmarkTask(spec) {
            let s = 4242 >>> 0;
            const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
            const words = [];
            for (let i = 0; i < spec.vocabulary; i++) words.push("w" + i);
            const vocabulary = this.createVocabularyFromText("user : gef . " + words.join(" "));
            const table = this.createEmbeddingTable(vocabulary, spec.embedding, 11);
            const model = this.initializeSequenceModel(vocabulary, table, spec.hidden, 13);
            const pick = k => Array.from({length: k}, () => "w" + Math.floor(rnd() * spec.vocabulary)).join(" ");
            const dataset = [];
            for (let i = 0; i < spec.examples; i++) {
                dataset.push({text: "user: " + pick(2 + Math.floor(rnd() * 9)) + ". gef: " + pick(2 + Math.floor(rnd() * 12)) + "."});
            }
            return {vocabulary, model, dataset};
        }

        loadPerformanceHistory() {
            if (this._perfHistory) return this._perfHistory;
            let list = [];
            try {
                if (typeof localStorage !== "undefined") {
                    const raw = localStorage.getItem("myai-gef-performance-history");
                    if (raw) list = JSON.parse(raw);
                }
            } catch (e) { list = []; }
            this._perfHistory = Array.isArray(list) ? list : [];
            return this._perfHistory;
        }

        savePerformanceRecord(record) {
            const list = this.loadPerformanceHistory();
            list.push(record);
            while (list.length > 30) list.shift();
            try { if (typeof localStorage !== "undefined") localStorage.setItem("myai-gef-performance-history", JSON.stringify(list)); }
            catch (e) { /* storage may be unavailable; the in-memory history still works */ }
        }

        // Trains the same synthetic task (fixed seeds) with the Engine 9 path and the
        // current (Engine 10) path, alternating runs so drift hits both equally, and
        // reports throughput, the speed-up, whether both end at the same loss, the
        // data-preparation cache effect, and a comparison with earlier results.
        //   options: examples, epochs, batchSize, vocabulary, repeats, tolerance (% allowed
        //   slowdown), baseline (JSON text of an earlier report/record, or "" = last
        //   stored result of the same size)
        async runPerformanceBenchmark(options) {
            const o = options || {};
            const clamp = (v, lo, hi, d) => { v = Math.floor(Number(v)); return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
            const spec = {
                examples: clamp(o.examples, 8, 4000, 64), epochs: clamp(o.epochs, 1, 20, 2),
                batchSize: clamp(o.batchSize, 2, 1024, 32), vocabulary: clamp(o.vocabulary, 1000, 30000, 1500),
                hidden: 48, embedding: 24, repeats: clamp(o.repeats, 1, 5, 2)
            };
            const tolerance = Number.isFinite(Number(o.tolerance)) && Number(o.tolerance) >= 0 ? Number(o.tolerance) : 10;
            const task = this.buildBenchmarkTask(spec);
            const lr = 0.003, bptt = 32;

            const legacy = {gpuFusedKernels: false, gpuPipeline: false, precomputeBatches: false, datasetCache: false,
                batchLayout: "random", autoBatchSize: false};
            const current = {batchSize: spec.batchSize};
            legacy.batchSize = spec.batchSize;

            // data preparation: cold vs cached
            const prepBench = this._withDefaults({datasetCache: true}, () => {
                this.clearDatasetCache();
                const a = now();
                const seqs = this.prepareSequenceDataset(task.dataset, task.vocabulary, task.model);
                const cold = now() - a;
                let warm = Infinity;
                for (let i = 0; i < 5; i++) {          // best of 5: the first hit still warms up the JIT
                    const b = now();
                    this.prepareSequenceDataset(task.dataset, task.vocabulary, task.model);
                    warm = Math.min(warm, now() - b);
                }
                // batch preparation (plan + packed GPU arrays), fresh sequence objects = cold
                const plan = MyAIGPUKit.MyAIGPU.planMemory({V: spec.vocabulary + 4, H: spec.hidden, E: spec.embedding, stagingCopies: 2});
                const fresh = seqs.map(s => ({...s}));
                const pack = list => {
                    const t = now();
                    for (let i = 0; i < list.length; i += spec.batchSize) {
                        const group = list.slice(i, i + spec.batchSize);
                        const p = MyAIGPUKit.MyAIGPU.planChunksFor(plan, group, {});
                        for (const c of p.chunks) MyAIGPUKit.packChunk(group, c.order, c.maxT);
                    }
                    return now() - t;
                };
                const packCold = pack(fresh), packWarm = pack(fresh);
                return {
                    datasetPrepareMs: {cold: +cold.toFixed(2), cached: +warm.toFixed(3)},
                    batchPrepareMs: {firstPass: +packCold.toFixed(2), reusedPass: +packWarm.toFixed(2)}
                };
            });

            const runOne = async over => {
                return this._withDefaults(over, async () => {
                    if (over.datasetCache === false) this.clearDatasetCache();
                    const model = JSON.parse(JSON.stringify(task.model));
                    // Training prints a lot; keep the console readable while benchmarking.
                    const realLog = console.log;
                    let res;
                    try {
                        console.log = () => {};
                        res = await this.trainLanguageModel(model, task.vocabulary, task.dataset, spec.epochs, lr, bptt,
                            {seed: 4242, profile: true, evaluationInterval: spec.epochs});
                    } finally {
                        console.log = realLog;
                    }
                    const t = res.timings && res.timings.training ? res.timings.training : {};
                    const compute = Number(t.computeMs) > 0 ? Number(t.computeMs) : Number(t.wallMs);
                    const perf = res.performance || {};
                    return {
                        tokensPerSecond: compute > 0 ? Math.round(res.tokensTrained / (compute / 1000)) : 0,
                        computeMs: Math.round(compute), wallMs: Math.round(Number(t.wallMs) || 0),
                        finalLoss: res.finalLoss, gpu: !!res.gpuTraining,
                        fastPath: perf.gpuFastPath || null, gpuWaitMs: perf.gpuWaitMs || 0
                    };
                });
            };

            const runs = {engine9: [], engine10: []};
            for (let r = 0; r < spec.repeats; r++) {
                runs.engine9.push(await runOne(legacy));
                runs.engine10.push(await runOne(current));
            }
            const best = list => list.reduce((a, c) => (c.tokensPerSecond > a.tokensPerSecond ? c : a), list[0]);
            const b9 = best(runs.engine9), b10 = best(runs.engine10);
            const lossDiff = Math.abs(b9.finalLoss - b10.finalLoss) / Math.max(Math.abs(b9.finalLoss), 1e-12);
            const speedup = b9.tokensPerSecond > 0 ? b10.tokensPerSecond / b9.tokensPerSecond : null;
            const gpuUsed = b10.gpu;
            const key = (gpuUsed ? "gpu" : "cpu") + "|v" + spec.vocabulary + "|n" + spec.examples + "|e" + spec.epochs + "|b" + spec.batchSize;

            const record = {
                engine: ENGINE_VERSION, when: new Date().toISOString(), key,
                tokensPerSecond: b10.tokensPerSecond, engine9PathTokensPerSecond: b9.tokensPerSecond
            };

            // earlier results to compare with
            let baseline = null, baselineFrom = null;
            if (typeof o.baseline === "string" && o.baseline.trim()) {
                let parsed;
                try { parsed = JSON.parse(o.baseline); } catch (e) { throw new Error("The baseline is not valid JSON: " + e.message); }
                const list = Array.isArray(parsed) ? parsed : [parsed.record || parsed];
                baseline = list.filter(r => r && r.key === key && Number(r.tokensPerSecond) > 0).pop() || null;
                baselineFrom = baseline ? "the baseline you supplied (engine " + baseline.engine + ")" : null;
                if (!baseline) baselineFrom = "no entry of the supplied baseline matches this benchmark size (" + key + ")";
            } else {
                baseline = this.loadPerformanceHistory().filter(r => r.key === key).pop() || null;
                baselineFrom = baseline ? "the last stored run of this size (engine " + baseline.engine + ", " + baseline.when + ")"
                    : "no earlier run of this size is stored yet";
            }
            const checks = [];
            if (speedup !== null) {
                checks.push({check: "Engine 10 path vs Engine 9 path", ok: speedup >= 1 - tolerance / 100,
                    detail: "x" + speedup.toFixed(2) + " (" + b10.tokensPerSecond + " vs " + b9.tokensPerSecond + " tokens/s)"});
            }
            checks.push({check: "both paths reach the same loss", ok: lossDiff <= 2e-3,
                detail: "relative difference " + lossDiff.toExponential(1)});
            if (baseline) {
                const ratio = b10.tokensPerSecond / baseline.tokensPerSecond;
                checks.push({check: "throughput vs earlier result", ok: ratio >= 1 - tolerance / 100,
                    detail: "x" + ratio.toFixed(2) + " (" + b10.tokensPerSecond + " vs " + baseline.tokensPerSecond + " tokens/s)"});
            }
            const status = checks.every(c => c.ok) ? "PASS" : "REGRESSION";
            this.savePerformanceRecord(record);

            return {
                status, engineVersion: ENGINE_VERSION, device: gpuUsed ? "GPU (WebGPU)" : "CPU",
                benchmark: {...spec, repeats: spec.repeats, allowedSlowdownPercent: tolerance},
                speedupVsEngine9Path: speedup === null ? null : +speedup.toFixed(3),
                engine9Path: {bestTokensPerSecond: b9.tokensPerSecond, runs: runs.engine9},
                engine10Path: {bestTokensPerSecond: b10.tokensPerSecond, runs: runs.engine10},
                preparation: prepBench,
                checks, comparedWith: baselineFrom,
                record,
                note: "Copy the 'record' value into the baseline field of a later run (or of another engine version) to compare them."
            };
        }

        // ---------------- blocks ----------------

        gpuBatchAdvice(args) {
            return this.reportAsync(async () => this.adviseBatchSize(
                this.parseJSON(args.MODEL, "Sequence model"),
                this.parseJSON(args.VOCAB, "Vocabulary"),
                this.parseJSON(args.DATASET, "Training dataset"),
                {measure: Number(args.MEASURE) === 1}
            ));
        }

        performanceBenchmark(args) {
            return this.reportAsync(async () => this.runPerformanceBenchmark({
                examples: args.EXAMPLES, epochs: args.EPOCHS, batchSize: args.BATCH, vocabulary: args.VOCABSIZE,
                baseline: String(args.BASELINE || ""), tolerance: args.TOLERANCE
            }));
        }

        clearEngineCaches() {
            this.clearDatasetCache();
            this._parseCache.clear();
            console.log("Engine caches cleared (prepared datasets and parsed JSON).");
        }

        enginePerformanceInfo() {
            return this.report(() => {
                const d = this.trainingDefaults || {};
                return {
                    engineVersion: ENGINE_VERSION,
                    settings: {
                        gpuFusedKernels: d.gpuFusedKernels !== false, gpuPipeline: d.gpuPipeline !== false,
                        precomputeBatches: d.precomputeBatches !== false, datasetCache: d.datasetCache !== false,
                        batchLayout: d.batchLayout || "random", autoBatchSize: d.autoBatchSize === true
                    },
                    datasetCache: {...this._datasetCacheStats},
                    lastDatasetPreparation: this._lastDatasetPrep || null,
                    storedBenchmarkRuns: this.loadPerformanceHistory().length
                };
            });
        }
    }

    Scratch.extensions.register(new MyAI());
})(Scratch);
