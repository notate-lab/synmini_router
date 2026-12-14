import base64, hashlib, json, re, sqlite3, time, unicodedata, zlib
import numpy as np
import yaml

def _f16_b64_to_np(item: dict) -> np.ndarray:
    raw = base64.b64decode(item.get("b64"))
    return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(item.get("shape"))

def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b

def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)

class YamlKVCacheRouter:
    STOP = set(["の","に","を","は","が","と","で","です","した","する","ため","おける","関する","および","から","や","また","その","この","いる","ある","され","れば","など","にも","し","て"])
    RE = re.compile(r"[\u4e00-\u9fff]+|[\u30a0-\u30ff]+|[\u3040-\u309f]{1,3}|[A-Za-z0-9_]+")

    def __init__(self, bundle_path: str, yaml_path: str, db_path: str = "clm_kv_router.db"):
        with open(bundle_path, "r", encoding="utf-8") as f:
            b = json.load(f)
        self.cfg = b.get("config")
        self.tgt_vocab = b.get("tgt_vocab")
        self.t2i = b.get("t2i")
        self.syn = b.get("canonical_syn", {})
        self.enc = {k: _f16_b64_to_np(v) for k, v in b.get("encoder").items()}
        self.dec = {k: _f16_b64_to_np(v) for k, v in b.get("decoders").items()}
        self.yaml_path = yaml_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_db()
        self.reload_yaml()

    def _init_db(self):
        self.conn.execute("CREATE TABLE IF NOT EXISTS target_kv_registry (target_id TEXT PRIMARY KEY, node_name TEXT, endpoint TEXT, agent_name TEXT, target_db TEXT, prefix_hash TEXT, cached_prefix TEXT, pooled_vec BLOB, load_ratio REAL, updated_at REAL)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS routed_context_log (doc_id TEXT PRIMARY KEY, selected_target_id TEXT, node_name TEXT, agent_name TEXT, target_db TEXT, canonical_prefix TEXT, kv_blob BLOB, created_at REAL)")
        self.conn.commit()

    def _norm(self, s: str) -> str:
        return unicodedata.normalize("NFKC", s).lower()

    def _tokenize(self, text: str):
        raw = self.RE.findall(unicodedata.normalize("NFKC", text))
        return list(self._norm(c) for c in raw if c.lower() not in self.STOP)[:self.cfg.get("max_src_len", 32)]

    def _ngrams(self, tok: str):
        if not tok:
            return list()
        s = f"<{tok}>"
        g = list(["FULL:" + tok]) + list(s[i:i+k] for k in range(1, 4) for i in range(len(s) - k + 1))
        bk = self.cfg.get("buckets")
        return list(zlib.crc32(x.encode("utf-8")) % bk for x in dict.fromkeys(g))[:24]

    def _attn(self, q_s, c_kv, q_w, k_w, v_w, o_w, causal=False):
        D, nH = self.cfg.get("d_model"), self.cfg.get("n_heads")
        dH = D // nH
        Tq, Tk = q_s.shape[0], c_kv.shape[0]
        q = (q_s @ q_w.T).reshape(Tq, nH, dH).transpose(1, 0, 2)
        k = (c_kv @ k_w.T).reshape(Tk, nH, dH).transpose(1, 0, 2)
        v = (c_kv @ v_w.T).reshape(Tk, nH, dH).transpose(1, 0, 2)
        sc = (q @ k.transpose(0, 2, 1)) / np.sqrt(dH)
        if causal and Tq > 1:
            mask = np.triu(np.ones((Tq, Tk), dtype=bool), k=1)
            sc = np.where(mask[None, :, :], -1e4, sc)
        at = _softmax(sc, axis=-1)
        out = (at @ v).transpose(1, 0, 2).reshape(Tq, D)
        return out @ o_w.T, at.mean(axis=0)

    def _encode(self, text: str):
        chunks = self._tokenize(text)
        S = self.cfg.get("max_src_len", 32)
        D = self.cfg.get("d_model")
        pad = chunks + list([""]) * (S - len(chunks))
        bag = self.enc.get("src_emb.bag.weight")
        pos = self.enc.get("src_pos")[0, :S]
        x = np.zeros((S, D), dtype=np.float32)
        for t, ch in enumerate(pad):
            ids = self._ngrams(ch)
            if ids:
                x[t] = bag[ids].mean(axis=0)
        x = x + pos
        for l in range(self.cfg.get("enc_layers")):
            p = f"layers.{l}"
            cn = _ln(x, self.enc.get(f"{p}.conv_norm.weight"), self.enc.get(f"{p}.conv_norm.bias"))
            dw_w = self.enc.get(f"{p}.local_conv.weight")[:, 0, :]
            dw_b = self.enc.get(f"{p}.local_conv.bias")
            kS = dw_w.shape[1]
            pd = kS // 2
            cn_pad = np.pad(cn, ((pd, pd), (0, 0)))
            dw_o = sum(cn_pad[k:k+S] * dw_w[:, k] for k in range(kS)) + dw_b
            x = x + (_gelu(dw_o) @ self.enc.get(f"{p}.conv_pw.weight").T + self.enc.get(f"{p}.conv_pw.bias"))
            n1 = _ln(x, self.enc.get(f"{p}.norm1.weight"), self.enc.get(f"{p}.norm1.bias"))
            c_kv = n1 @ self.enc.get(f"{p}.attn.kv_down.weight").T
            ao, _ = self._attn(n1, c_kv, self.enc.get(f"{p}.attn.q_proj.weight"), self.enc.get(f"{p}.attn.k_up.weight"), self.enc.get(f"{p}.attn.v_up.weight"), self.enc.get(f"{p}.attn.o_proj.weight"), False)
            x = x + ao
            n2 = _ln(x, self.enc.get(f"{p}.norm2.weight"), self.enc.get(f"{p}.norm2.bias"))
            f1 = _gelu(n2 @ self.enc.get(f"{p}.ffn.0.weight").T + self.enc.get(f"{p}.ffn.0.bias"))
            x = x + (f1 @ self.enc.get(f"{p}.ffn.2.weight").T + self.enc.get(f"{p}.ffn.2.bias"))
        skv = _ln(x, self.enc.get("out_norm.weight"), self.enc.get("out_norm.bias")) @ self.enc.get("shared_kv_proj.weight").T
        pooled = skv.mean(axis=0)
        pooled = pooled / (np.linalg.norm(pooled) + 1e-9)
        return skv, chunks, pooled.astype(np.float32)

    def _decode(self, tp: str, chunks: list, skv: np.ndarray, use_copy: bool, max_t: int):
        bV = len(self.tgt_vocab)
        dV = list(self.tgt_vocab)
        dM = dict(self.t2i)
        sIds = np.zeros(skv.shape[0], dtype=np.int32)
        for i, ch in enumerate(chunks):
            if ch not in dM:
                dM[ch] = len(dV)
                dV.append(ch)
            sIds[i] = dM.get(ch)
        totV = len(dV)
        gen_ids = list([1])
        seen = set()
        res = list()
        first_p = None
        emb_w = self.dec.get(f"{tp}.tgt_emb.weight")
        pos_w = self.dec.get(f"{tp}.tgt_pos")[0]

        for st in range(max_t):
            T = len(gen_ids)
            e_idx = list(gid if gid < bV else 3 for gid in gen_ids)
            x = emb_w[e_idx] + pos_w[:T]
            s_skv, l_ca = None, None
            for idx in range(self.cfg.get("dec_layers")):
                p = f"{tp}.layers.{idx}"
                h1 = _ln(x, self.dec.get(f"{p}.norm1.weight"), self.dec.get(f"{p}.norm1.bias"))
                c_ks = (h1 @ self.dec.get(f"{p}.self_attn.kv_down.weight").T) if idx == 0 else s_skv
                if idx == 0:
                    s_skv = c_ks
                sa, _ = self._attn(h1, c_ks, self.dec.get(f"{p}.self_attn.q_proj.weight"), self.dec.get(f"{p}.self_attn.k_up.weight"), self.dec.get(f"{p}.self_attn.v_up.weight"), self.dec.get(f"{p}.self_attn.o_proj.weight"), True)
                x = x + sa
                h2 = _ln(x, self.dec.get(f"{p}.norm2.weight"), self.dec.get(f"{p}.norm2.bias"))
                ca, ma = self._attn(h2, skv, self.dec.get(f"{p}.cross_attn.q_proj.weight"), self.dec.get(f"{p}.cross_attn.k_up.weight"), self.dec.get(f"{p}.cross_attn.v_up.weight"), self.dec.get(f"{p}.cross_attn.o_proj.weight"), False)
                if idx == self.cfg.get("dec_layers") - 1:
                    l_ca = ma
                x = x + ca
                h3 = _ln(x, self.dec.get(f"{p}.norm3.weight"), self.dec.get(f"{p}.norm3.bias"))
                f1 = _gelu(h3 @ self.dec.get(f"{p}.ffn.0.weight").T + self.dec.get(f"{p}.ffn.0.bias"))
                x = x + (f1 @ self.dec.get(f"{p}.ffn.2.weight").T + self.dec.get(f"{p}.ffn.2.bias"))
            lh = _ln(x, self.dec.get(f"{tp}.out_norm.weight"), self.dec.get(f"{tp}.out_norm.bias"))[-1]
            gp = _softmax(lh @ self.dec.get(f"{tp}.vocab_proj.weight").T)
            fp = np.zeros(totV, dtype=np.float32)
            cc = np.zeros(totV, dtype=np.float32)
            if not use_copy:
                fp[:bV] = gp
            else:
                pg = 1.0 / (1.0 + np.exp(-float((lh @ self.dec.get(f"{tp}.p_gen_proj.weight").T + self.dec.get(f"{tp}.p_gen_proj.bias"))[0])))
                fp[:bV] = pg * gp
                lc = l_ca[-1]
                for s, sid in enumerate(sIds):
                    if sid > 3:
                        a = (1.0 - pg) * float(lc[s])
                        fp[sid] += a
                        cc[sid] += a
            if st == 0:
                first_p = fp.copy()
            for sid in seen:
                if sid >= 4:
                    fp[sid] = -1.0
            bid = int(np.argmax(fp))
            seen.add(bid)
            gen_ids.append(bid)
            if bid == 2:
                break
            if bid > 3:
                res.append({"word": dV[bid], "prob": round(float(fp[bid]), 4), "mode": "Copy" if (use_copy and cc[bid] > fp[bid] - cc[bid]) else "Gen"})
        return res, first_p

    def reload_yaml(self):
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f)
        self.weights = y.get("routing_weights", {"domain_score": 0.45, "kv_cache_hit": 0.40, "server_capacity": 0.15})
        self.thresh = y.get("thresholds", {"semantic_hit_min": 0.72, "fallback_min_score": 0.30})
        self.targets = list(t for t in y.get("targets", list()) if t.get("enabled", True))
        for t in self.targets:
            srv = t.get("llm_server")
            _, _, pooled = self._encode(srv.get("warmup_text", srv.get("cached_prefix", "")))
            cp = srv.get("cached_prefix", "")
            ph = hashlib.sha256(cp.encode("utf-8")).hexdigest()[:16]
            self.conn.execute("INSERT OR REPLACE INTO target_kv_registry VALUES (?,?,?,?,?,?,?,?,?,?)",
                (t.get("id"), srv.get("node_name"), srv.get("endpoint"), t.get("agent_name"), t.get("target_db"), ph, cp, pooled.tobytes(), float(srv.get("initial_load", 0.2)), time.time()))
        self.conn.commit()

    def route(self, doc_id: str, text: str) -> dict:
        t0 = time.time()
        skv, chunks, q_vec = self._encode(text)
        idx_res, _ = self._decode("index", chunks, skv, True, 6)
        cmp_res, _ = self._decode("compress", chunks, skv, True, 3)
        rt_res, rt_p = self._decode("route", chunks, skv, False, 2)
        dom_label = rt_res[1].get("word") if len(rt_res) > 1 else "一般"
        tag_str = ",".join(list(x.get("word") for x in idx_res[:3]))
        can_prefix = f"[DOMAIN:{dom_label}] [TAGS:{tag_str}]"
        ph = hashlib.sha256(can_prefix.encode("utf-8")).hexdigest()[:16]
        rows = self.conn.execute("SELECT target_id, node_name, endpoint, agent_name, target_db, prefix_hash, pooled_vec, load_ratio FROM target_kv_registry").fetchall()
        t_map = {t.get("id"): t for t in self.targets}
        cands, fb = list(), None
        for tid, nn, ep, ag, db, r_hash, v_blob, lr in rows:
            tc = t_map.get(tid)
            if not tc:
                continue
            dp = list(float(rt_p[self.t2i.get(self._norm(tg))]) for tg in tc.get("domain_tags", list()) if self._norm(tg) in self.t2i)
            d_sc = max(dp) if dp else 0.05
            sim = float(np.dot(q_vec, np.frombuffer(v_blob, dtype=np.float32)))
            ex = 1.0 if r_hash == ph else 0.0
            kv_sc = 1.0 if ex > 0.5 else max(0.0, sim)
            fc = max(0.0, 1.0 - float(lr))
            tot = self.weights.get("domain_score") * d_sc + self.weights.get("kv_cache_hit") * kv_sc + self.weights.get("server_capacity") * fc
            ht = "EXACT_PREFIX_KV_HIT" if ex >= 1.0 else ("SEMANTIC_KV_HIT" if sim >= self.thresh.get("semantic_hit_min") else "COLD_ROUTE")
            item = {"target_id": tid, "total_score": round(tot, 4), "hit_type": ht, "llm_server": {"node_name": nn, "endpoint": ep, "load_ratio": round(float(lr), 3)}, "agent_name": ag, "target_db": db, "metrics": {"domain_score": round(d_sc, 4), "semantic_kv_sim": round(sim, 4), "free_capacity": round(fc, 3)}}
            cands.append(item)
            if tc.get("is_fallback"):
                fb = item
        cands.sort(key=lambda x: x.get("total_score"), reverse=True)
        best = cands[0]
        if best.get("total_score") < self.thresh.get("fallback_min_score", 0.30) and fb:
            best = fb
        self.conn.execute("INSERT OR REPLACE INTO routed_context_log VALUES (?,?,?,?,?,?,?,?)",
            (doc_id, best.get("target_id"), best.get("llm_server").get("node_name"), best.get("agent_name"), best.get("target_db"), can_prefix, skv.astype(np.float16).tobytes(), time.time()))
        self.conn.commit()
        syns = list(f"{c} -> {self.syn.get(c)}" for c in chunks if c in self.syn)
        return {"doc_id": doc_id, "routing_decision": best, "context_features": {"canonical_prefix": can_prefix, "index_tags": idx_res, "synonyms": list(dict.fromkeys(syns)), "compress_tags": cmp_res, "route_tags": rt_res, "chunks": chunks}, "all_candidates": cands, "latency_ms": round((time.time() - t0) * 1000.0, 2)}
