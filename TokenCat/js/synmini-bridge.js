(() => {
  const setF32 = (a, i, v) => a.set(Float32Array.of(v), i);
  const setU8  = (a, i, v) => a.set(Uint8Array.of(v), i);
  const setU32 = (a, i, v) => a.set(Uint32Array.of(v), i);
  const setI32 = (a, i, v) => a.set(Int32Array.of(v), i);
  const getW = (o, k) => Reflect.get(o, k);
  let MODEL = null;
  const cache = new Map();

  function f16ToF32(b64) {
    const bin = atob(b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) setU8(bytes, i, bin.charCodeAt(i));
    const u16 = new Uint16Array(bytes.buffer), f32 = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16.at(i), s = (h & 0x8000) >> 15, e = (h & 0x7C00) >> 10, f = h & 0x03FF;
      setF32(f32, i, e === 0 ? (s?-1:1)*Math.pow(2,-14)*(f/1024) : e === 31 ? (f?NaN:(s?-1:1)*Infinity) : (s?-1:1)*Math.pow(2,e-15)*(1+f/1024));
    }
    return f32;
  }
  const CRC = (() => {
    const t = new Uint32Array(256);
    for (let i = 0; i < 256; i++) { let c = i; for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1); setU32(t, i, c); }
    return t;
  })();
  function crc32(str) {
    const b = new TextEncoder().encode(str); let c = 0xFFFFFFFF;
    for (let i = 0; i < b.length; i++) c = (c >>> 8) ^ CRC.at((c ^ b.at(i)) & 0xFF);
    return (c ^ 0xFFFFFFFF) >>> 0;
  }
  const STOP = new Set(Array.of("の","に","を","は","が","と","で","です","した","する","ため","おける","関する","および","から","や","また","その","この","いる","ある","され","れば","など","にも","し","て"));
  const RE = new RegExp("[\\u4e00-\\u9fff]+|[\\u30a0-\\u30ff]+|[\\u3040-\\u309f]{1,3}|[A-Za-z0-9_]+", "g");
  const tok = (t, m) => (t.normalize("NFKC").match(RE) || Array.of()).filter(c => !STOP.has(c.toLowerCase())).slice(0, m).map(c => c.normalize("NFKC").toLowerCase());
  function ngrams(t, b) {
    if (!t) return Array.of();
    const s = "<" + t + ">", g = Array.of("FULL:" + t);
    for (let k = 1; k <= 3; k++) for (let i = 0; i <= s.length - k; i++) g.push(s.slice(i, i + k));
    return Array.from(new Set(g)).slice(0, 24).map(x => crc32(x) % b);
  }
  function ln(x, w, b) {
    const D = w.length, out = new Float32Array(x.length), S = x.length / D;
    for (let t = 0; t < S; t++) {
      const o = t * D; let m = 0; for (let i = 0; i < D; i++) m += x.at(o + i); m /= D;
      let v = 0; for (let i = 0; i < D; i++) { const d = x.at(o + i) - m; v += d * d; }
      const inv = 1 / Math.sqrt(v / D + 1e-5);
      for (let i = 0; i < D; i++) setF32(out, o + i, (x.at(o + i) - m) * inv * w.at(i) + b.at(i));
    }
    return out;
  }
  function lin(x, w, b, iD, oD) {
    const S = x.length / iD, out = new Float32Array(S * oD);
    for (let t = 0; t < S; t++) {
      const xo = t * iD, oo = t * oD;
      for (let o = 0; o < oD; o++) { let s = b ? b.at(o) : 0, wo = o * iD; for (let i = 0; i < iD; i++) s += x.at(xo + i) * w.at(wo + i); setF32(out, oo + o, s); }
    }
    return out;
  }
  function gelu(x) {
    const out = new Float32Array(x.length), c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < x.length; i++) { const v = x.at(i); setF32(out, i, 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)))); }
    return out;
  }
  function smax(a) {
    let mx = -Infinity; for (let i = 0; i < a.length; i++) if (a.at(i) > mx) mx = a.at(i);
    let sum = 0; const out = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) { const e = Math.exp(a.at(i) - mx); setF32(out, i, e); sum += e; }
    for (let i = 0; i < a.length; i++) setF32(out, i, out.at(i) / sum);
    return out;
  }

  function attn(qS, cKv, sQ, sK, D, rk, nH, qW, kW, vW, oW, causal) {
    const dH = D / nH, sc = 1 / Math.sqrt(dH), q = lin(qS, qW, null, D, D), k = lin(cKv, kW, null, rk, D), v = lin(cKv, vW, null, rk, D);
    const out = new Float32Array(sQ * D), mA = new Float32Array(sQ * sK);
    for (let h = 0; h < nH; h++) {
      const ho = h * dH;
      for (let tq = 0; tq < sQ; tq++) {
        const s = new Float32Array(sK);
        for (let tk = 0; tk < sK; tk++) {
          if (causal && tk > tq) { setF32(s, tk, -1e4); continue; }
          let dot = 0; for (let d = 0; d < dH; d++) dot += q.at(tq * D + ho + d) * k.at(tk * D + ho + d);
          setF32(s, tk, dot * sc);
        }
        const p = smax(s);
        for (let tk = 0; tk < sK; tk++) setF32(mA, tq * sK + tk, mA.at(tq * sK + tk) + p.at(tk) / nH);
        for (let d = 0; d < dH; d++) { let val = 0; for (let tk = 0; tk < sK; tk++) val += p.at(tk) * v.at(tk * D + ho + d); setF32(out, tq * D + ho + d, val); }
      }
    }
    return { out: lin(out, oW, null, D, D), mA };
  }
  function encode(text) {
    if (!MODEL) return null;
    if (cache.has(text)) return cache.get(text);
    const c = MODEL.config, e = MODEL.enc, D = c.d_model, rk = c.kv_lora_rank, S = c.max_src_len || 32;
    const ch = tok(text, S), pad = ch.slice(); while (pad.length < S) pad.push("");
    const bag = getW(e, "src_emb.bag.weight").data, pos = getW(e, "src_pos").data; let x = new Float32Array(S * D);
    for (let t = 0; t < S; t++) {
      const ids = ngrams(pad.at(t), c.buckets);
      if (ids.length) {
        for (const id of ids) for (let d = 0; d < D; d++) setF32(x, t * D + d, x.at(t * D + d) + bag.at(id * D + d));
        for (let d = 0; d < D; d++) setF32(x, t * D + d, x.at(t * D + d) / ids.length);
      }
      for (let d = 0; d < D; d++) setF32(x, t * D + d, x.at(t * D + d) + pos.at(t * D + d));
    }
    for (let l = 0; l < c.enc_layers; l++) {
      const p = "layers." + l, cn = ln(x, getW(e, p + ".conv_norm.weight").data, getW(e, p + ".conv_norm.bias").data);
      const kS = getW(e, p + ".local_conv.weight").shape.at(2), pd = Math.floor(kS / 2), dwW = getW(e, p + ".local_conv.weight").data, dwB = getW(e, p + ".local_conv.bias").data, dwO = new Float32Array(S * D);
      for (let t = 0; t < S; t++) for (let d = 0; d < D; d++) { let s = dwB.at(d); for (let k = 0; k < kS; k++) { const st = t + k - pd; if (st >= 0 && st < S) s += cn.at(st * D + d) * dwW.at(d * kS + k); } setF32(dwO, t * D + d, s); }
      const pw = lin(gelu(dwO), getW(e, p + ".conv_pw.weight").data, getW(e, p + ".conv_pw.bias").data, D, D);
      for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + pw.at(i));
      const n1 = ln(x, getW(e, p + ".norm1.weight").data, getW(e, p + ".norm1.bias").data), cKv = lin(n1, getW(e, p + ".attn.kv_down.weight").data, null, D, rk);
      const aR = attn(n1, cKv, S, S, D, rk, c.n_heads, getW(e, p + ".attn.q_proj.weight").data, getW(e, p + ".attn.k_up.weight").data, getW(e, p + ".attn.v_up.weight").data, getW(e, p + ".attn.o_proj.weight").data, false);
      for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + aR.out.at(i));
      const n2 = ln(x, getW(e, p + ".norm2.weight").data, getW(e, p + ".norm2.bias").data), fD = getW(e, p + ".ffn.0.weight").shape.at(0);
      const f2 = lin(gelu(lin(n2, getW(e, p + ".ffn.0.weight").data, getW(e, p + ".ffn.0.bias").data, D, fD)), getW(e, p + ".ffn.2.weight").data, getW(e, p + ".ffn.2.bias").data, fD, D);
      for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + f2.at(i));
    }
    const skv = lin(ln(x, getW(e, "out_norm.weight").data, getW(e, "out_norm.bias").data), getW(e, "shared_kv_proj.weight").data, null, D, rk);
    const pooled = new Float32Array(rk);
    for (let t = 0; t < S; t++) for (let r = 0; r < rk; r++) setF32(pooled, r, pooled.at(r) + skv.at(t * rk + r) / S);
    let norm = 0; for (let r = 0; r < rk; r++) norm += pooled.at(r) * pooled.at(r); norm = Math.sqrt(norm) + 1e-9;
    for (let r = 0; r < rk; r++) setF32(pooled, r, pooled.at(r) / norm);
    const res = { skv, pooled, chunks: ch }; cache.set(text, res); return res;
  }
  function decode(tp, chunks, sKv, useCopy, maxT) {
    const c = MODEL.config, d = MODEL.dec, tv = MODEL.tgt_vocab, D = c.d_model, rk = c.kv_lora_rank, S = sKv.length / rk, bV = tv.length;
    const eosId = 2, unkId = 3, dV = tv.slice(), dM = Object.assign({}, MODEL.t2i), sIds = new Int32Array(S).fill(0);
    for (let i = 0; i < chunks.length; i++) { const ch = chunks.at(i); if (getW(dM, ch) === undefined) { Reflect.set(dM, ch, dV.length); dV.push(ch); } setI32(sIds, i, getW(dM, ch)); }
    const totV = dV.length, genIds = Array.of(1), seen = new Set(), res = Array.of(), embW = getW(d, tp + ".tgt_emb.weight").data, posW = getW(d, tp + ".tgt_pos").data;
    for (let st = 0; st < maxT; st++) {
      const T = genIds.length; let x = new Float32Array(T * D);
      for (let t = 0; t < T; t++) { const ei = genIds.at(t) < bV ? genIds.at(t) : unkId; for (let k = 0; k < D; k++) setF32(x, t * D + k, embW.at(ei * D + k) + posW.at(t * D + k)); }
      let sSKv = null, lCA = null;
      for (let idx = 0; idx < c.dec_layers; idx++) {
        const p = tp + ".layers." + idx, h1 = ln(x, getW(d, p + ".norm1.weight").data, getW(d, p + ".norm1.bias").data);
        const cKS = idx === 0 ? (sSKv = lin(h1, getW(d, p + ".self_attn.kv_down.weight").data, null, D, rk)) : sSKv;
        const sa = attn(h1, cKS, T, T, D, rk, c.n_heads, getW(d, p + ".self_attn.q_proj.weight").data, getW(d, p + ".self_attn.k_up.weight").data, getW(d, p + ".self_attn.v_up.weight").data, getW(d, p + ".self_attn.o_proj.weight").data, true);
        for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + sa.out.at(i));
        const h2 = ln(x, getW(d, p + ".norm2.weight").data, getW(d, p + ".norm2.bias").data);
        const ca = attn(h2, sKv, T, S, D, rk, c.n_heads, getW(d, p + ".cross_attn.q_proj.weight").data, getW(d, p + ".cross_attn.k_up.weight").data, getW(d, p + ".cross_attn.v_up.weight").data, getW(d, p + ".cross_attn.o_proj.weight").data, false);
        if (idx === c.dec_layers - 1) lCA = ca.mA;
        for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + ca.out.at(i));
        const h3 = ln(x, getW(d, p + ".norm3.weight").data, getW(d, p + ".norm3.bias").data), fD = getW(d, p + ".ffn.0.weight").shape.at(0);
        const f2 = lin(gelu(lin(h3, getW(d, p + ".ffn.0.weight").data, getW(d, p + ".ffn.0.bias").data, D, fD)), getW(d, p + ".ffn.2.weight").data, getW(d, p + ".ffn.2.bias").data, fD, D);
        for (let i = 0; i < x.length; i++) setF32(x, i, x.at(i) + f2.at(i));
      }
      const lH = ln(x, getW(d, tp + ".out_norm.weight").data, getW(d, tp + ".out_norm.bias").data).subarray((T - 1) * D, T * D);
      const gP = smax(lin(lH, getW(d, tp + ".vocab_proj.weight").data, null, D, bV)), fP = new Float32Array(totV);
      if (!useCopy) fP.set(gP);
      else {
        const pG = 1 / (1 + Math.exp(-lin(lH, getW(d, tp + ".p_gen_proj.weight").data, getW(d, tp + ".p_gen_proj.bias").data, D, 1).at(0)));
        for (let i = 0; i < bV; i++) setF32(fP, i, pG * gP.at(i));
        const lC = lCA.subarray((T - 1) * S, T * S);
        for (let s = 0; s < S; s++) { const sid = sIds.at(s); if (sid > 3) setF32(fP, sid, fP.at(sid) + (1 - pG) * lC.at(s)); }
      }
      let bId = eosId, bP = -1;
      for (let i = 0; i < totV; i++) if (!(i >= 4 && seen.has(i)) && fP.at(i) > bP) { bP = fP.at(i); bId = i; }
      seen.add(bId); genIds.push(bId);
      if (bId === eosId) break;
      if (bId > 3) res.push({ word: dV.at(bId), prob: fP.at(bId) });
    }
    return res;
  }
  window.SynMiniV6 = {
    isReady: () => MODEL !== null,
    loadBundleJson: (j) => {
      const enc = {}, dec = {};
      for (const ent of Object.entries(j.encoder)) Reflect.set(enc, ent.at(0), { data: f16ToF32(ent.at(1).b64), shape: ent.at(1).shape });
      for (const ent of Object.entries(j.decoders)) Reflect.set(dec, ent.at(0), { data: f16ToF32(ent.at(1).b64), shape: ent.at(1).shape });
      MODEL = { config: j.config, tgt_vocab: j.tgt_vocab, t2i: j.t2i, enc, dec }; cache.clear();
    },
    embed: (txt) => { const e = encode(txt); return e ? e.pooled : new Float32Array(MODEL ? MODEL.config.kv_lora_rank : 40); },
    analyze: (txt) => { const e = encode(txt); return e ? { tags: decode("index", e.chunks, e.skv, true, 6), route: decode("route", e.chunks, e.skv, false, 2) } : null; }
  };
  function mount() {
    if (document.getElementById("synmini-panel")) return;
    const p = document.createElement("div"); p.id = "synmini-panel"; p.className = "card";
    const b = document.createElement("b"); b.textContent = "SynMini-CLM v6 ニューラル推論 ＆ ルーティング検証"; p.appendChild(b);
    const r1 = document.createElement("div"); r1.style.cssText = "margin-top:8px;display:flex;gap:10px;align-items:center";
    const fi = document.createElement("input"); fi.type = "file"; fi.accept = ".json";
    const st = document.createElement("small"); st.textContent = "model_bundle.json 未読込";
    r1.appendChild(fi); r1.appendChild(st); p.appendChild(r1);
    const r2 = document.createElement("div"); r2.className = "mcp-bar";
    const qi = document.createElement("input"); qi.type = "text"; qi.className = "mcp-in"; qi.value = "社内システムに記録されたワクチン接種のログと、臨床検査および感染症の集計テーブルです。";
    const bt = document.createElement("button"); bt.type = "button"; bt.className = "btn btn-live"; bt.textContent = "特徴語・ルート推論";
    r2.appendChild(qi); r2.appendChild(bt); p.appendChild(r2);
    const out = document.createElement("div"); out.style.cssText = "margin-top:10px;color:#4ade80;font-size:13px"; out.textContent = "model_bundle.json を選択すると結果が表示されます。";
    p.appendChild(out);
    const t = document.getElementById("compression-detail-root");
    if (t && t.parentNode) t.parentNode.insertBefore(p, t); else document.body.appendChild(p);
const run = () => {
if (!window.SynMiniV6.isReady()) return;
const r = window.SynMiniV6.analyze(qi.value);
if (r) out.textContent = "【特徴語】 " + r.tags.map(x => x.word + "(" + (x.prob*100).toFixed(0) + "%)").join(", ") + "  |  【ルーティング先】 " + r.route.map(x => x.word).join(" / ");
};
fi.addEventListener("change", e => {
const f = e.target.files ? e.target.files.item(0) : null; if (!f) return;
const rd = new FileReader();
rd.onload = ev => { window.SynMiniV6.loadBundleJson(JSON.parse(String(ev.target.result))); st.textContent = "読込完了: " + f.name; const s = document.getElementById("model"); if (s) s.value = "synmini"; if (window.triggerTokenCatRebuild) window.triggerTokenCatRebuild(); run(); };
rd.readAsText(f);
});
bt.addEventListener("click", run);
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount); else mount();
})();