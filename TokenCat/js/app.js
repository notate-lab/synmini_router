const SAMPLE_INLINE = "{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"トークンの有効期限を確認して\"}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Read\",\"input\":{\"file_path\":\"src/auth.ts\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"トークンの有効期限は expiresIn で設定する。リフレッシュ処理は refreshToken() が担当。有効期限が切れる前にトークンを更新する。\\n有効期限の初期値は1時間。リフレッシュ処理は自動で実行される。\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"Grep\",\"input\":{\"pattern\":\"expiresIn\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t2\",\"content\":\"src/auth.ts: トークンの有効期限は expiresIn で設定する。\\nsrc/config.ts: expiresIn の初期値は3600\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t3\",\"name\":\"Read\",\"input\":{\"file_path\":\"src/auth.ts\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t3\",\"content\":\"トークンの有効期限は expiresIn で設定する。リフレッシュ処理は refreshToken() が担当。有効期限が切れる前にトークンを更新する。\\n有効期限の初期値は1時間。リフレッシュ処理は自動で実行される。\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t4\",\"name\":\"Grep\",\"input\":{\"pattern\":\"トークンの有効期限 リフレッシュ処理  expiresIn\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t4\",\"content\":\"src/auth.ts: トークンの有効期限は expiresIn で設定する。リフレッシュ処理は refreshToken() が担当。\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t5\",\"name\":\"WebSearch\",\"input\":{\"query\":\"東京の天気予報\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t5\",\"content\":\"東京は晴れ。最高気温は18度。降水確率は10%。\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t6\",\"name\":\"WebSearch\",\"input\":{\"query\":\"今日の昼ごはん おすすめ\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t6\",\"content\":\"東京駅のランチおすすめ1位はラーメン横丁。2位は寿司の美登利。\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t7\",\"name\":\"Read\",\"input\":{\"file_path\":\"LICENSE\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t7\",\"content\":\"Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the Software without restriction. THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND.\\nIN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY.\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t8\",\"name\":\"Glob\",\"input\":{\"pattern\":\"src/**/*.ts\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t8\",\"content\":\"src/auth.ts\\nsrc/config.ts\\nsrc/index.ts\\nsrc/refresh.ts\"}]}}\n{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t9\",\"name\":\"Read\",\"input\":{\"file_path\":\"src/refresh.ts\"}}]}}\n{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t9\",\"content\":\"リフレッシュ処理の詳細。トークンの有効期限が近づくと refreshToken() が呼ばれる。新しいトークンが発行される。有効期限の情報は expiresIn に格納される。\\n失敗した場合は再試行が行われる。\"}]}}";
									
									
									const API_BASE = location.protocol === 'file:' ? 'http://localhost:8080' : '';
									const $ = i => document.getElementById(i);
									let ALL = [], RAW = [], INFO = '', ERR = '', MODEL = null, TOK = 0, LIVE_MODE = false;
									
									const norm = v => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return v.map(x => x / n); };
									const cos = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
									const mean = vs => { const m = new Float32Array(vs[0].length); for (const v of vs) for (let i = 0; i < m.length; i++) m[i] += v[i]; return m; };
									const D = 512;
									const bigram = t => {
										const v = new Float32Array(D);
										t = t.toLowerCase();
										for (let i = 0; i < t.length - 1; i++) v[((t.charCodeAt(i) * 31 + t.charCodeAt(i + 1)) >>> 0) % D]++;
										return norm(v);
									};
									const clamp = x => Math.max(0, Math.min(1, x));
									
									// 変更後（x / 0.6 を x / 0.35 に変更）
									const MODELS = {
										bigram: {
											id: 'bigram',
											label: '軽量文字bigram',
											cal: x => clamp(x / 0.35),
											cal1: x => x,
											embed: async t => bigram(t)
										},
										synmini: {
											id: 'synmini',
											label: 'SynMini-CLM v6',
											cal: x => clamp((x - 0.55) / 0.40),
											cal1: x => clamp((x - 0.85) / 0.14),
											embed: async t => (window.SynMiniV6 && window.SynMiniV6.isReady()) ? window.SynMiniV6.embed(t) : bigram(t)
										}

										
										
									};
									
									const est = t => { let a = 0, n = 0; for (const c of t) c.charCodeAt(0) < 128 ? a++ : n++; return Math.ceil(a / 4 + n / 1.5); };
									const ERRW = /error|exception|failed|failure|critical|fatal|crash|panic|abort|timeout|denied|rejected|エラー|失敗/i;
									const strip = t => t.replace(/\x1b\[[0-9;]*m/g, '').replace(/[\t ]+$/gm, '').replace(/\n{3,}/g, '\n\n');
									
									function detectType(t) {
										if (/^\s*[\[{]/.test(t)) { try { JSON.parse(t); return 'json'; } catch {} }
											if (/^(diff --git|@@|--- a\/)/m.test(t)) return 'diff';
											const L = t.split('\n'), r = re => L.filter(l => re.test(l)).length / L.length;
											if (L.length >= 5 && r(/^[^\s:][^:]*:\d+[:-]/) > 0.6) return 'search';
											if (L.length >= 8 && r(/error|fail|pass|warn|\|\||npm |^\s*(at|File)/i) > 0.3) return 'log';
											return 'text';
										}
										
										function precompress(orig, t, ty) {
											let c = t;
											if (ty === 'log') {
												const L = t.split('\n');
												c = L.filter((l, i) => ERRW.test(l) || i < 3 || i >= L.length - 3).join('\n');
											} else if (ty === 'diff') {
												const L = t.split('\n');
												c = L.filter((l, i) => !/^ /.test(l) || /^[+-]/.test(L[i - 1] || '') || /^[+-]/.test(L[i + 1] || '')).join('\n');
											}
											const o = est(orig);
											return { csave: o ? Math.max(0, 1 - est(c) / o) : 0, c };
										}
										
										async function prepare(ev, m) {
											const out = [];
											for (const e of ev) {
												const t = strip(e.result), ty = detectType(t), i = await m.embed(e.intent);
												const s = [];
												if (ty === 'text') {
													for (const x of e.result.split(/(?<=[。！？\n])/).filter(x => x.trim()).slice(0, 40)) {
														s.push([await m.embed(x), est(x)]);
													}
												}
												const pc = precompress(e.result, t, ty);
												out.push({
														...e,
														ty,
														cs: pc.csave,
														tok: e.input_tokens ?? est(e.result),
														s,
														tt: s.reduce((a, x) => a + x[1], 0) || 1,
														q: await m.embed(e.query),
														i,
														r: await m.embed((ty === 'text' ? e.result : pc.c).slice(0, 2000))
												});
											}
											return out;
										}
										
										function saved(e, keep) {
											const sc = e.s.map(([v, c]) => [cos(v, e.i), c]).sort((a, b) => b[0] - a[0]);
											let k = 0;
											for (const [, c] of sc) {
												if (k + c > e.tt * keep) break;
												k += c;
											}
											return Math.round(e.tok * (1 - k / e.tt));
										}
										
										function analyze(P, th, keep, m) {
											const S = m.cal, S1 = m.cal1;
											const o = { w1: 0, w2: 0, w3: 0, w4: 0, comp: 0, by: {}, total: P.reduce((a, e) => a + e.tok, 0) };
											const g = {};
											for (const e of P) (g[e.tool] ??= []).push(e.r);
											const prof = Object.fromEntries(Object.entries(g).map(([k, v]) => [k, norm(mean(v))]));
											P.forEach((e, n) => {
													const prev = P.slice(0, n);
													if (prev.some(p => S1(cos(e.q, p.q)) >= th.w1)) return o.w1 += e.tok;
													const ms = prev.length ? S(Math.max(...prev.map(p => cos(e.q, p.r)))) : 0;
													if (1 - ms < th.w2) return o.w2 += e.tok;
													if (S(cos(e.i, prof[e.tool])) < th.w3) return o.w3 += e.tok;
													if (S(cos(e.i, e.r)) < th.w4) return o.w4 += e.tok;
													const x = e.ty === 'text' ? saved(e, keep) : Math.round(e.tok * e.cs);
													o.comp += x;
													o.by[e.ty] = (o.by[e.ty] || 0) + x;
											});
											return o;
										}
										
										const txt = c => typeof c === 'string' ? c : Array.isArray(c) ? c.map(b => b.text ?? txt(b.content)).join('\n') : '';
										function parseClaudeJsonl(s) {
											const ev = [], pend = {};
											let q = '';
											for (const l of s.split('\n')) {
												if (!l.trim()) continue;
												let o;
												try { o = JSON.parse(l); } catch { continue; }
												const m = o.message;
												if (!m) continue;
												const c = Array.isArray(m.content) ? m.content : [{ type: 'text', text: m.content }];
												for (const b of c) {
													if (o.type === 'user' && b.type === 'text') q = b.text;
													else if (b.type === 'tool_use') {
														const i = JSON.stringify(b.input);
														pend[b.id] = { query: i, intent: q + ' ' + i, tool: b.name };
													} else if (b.type === 'tool_result' && pend[b.tool_use_id]) {
														const e = pend[b.tool_use_id];
														e.result = txt(b.content);
														ev.push(e);
													}
												}
											}
											return ev;
										}
										
										function parseCopilot(s) {
											const ev = [];
											for (const r of s.requests || []) {
												const q = r.message?.text || '';
												for (const p of r.response || []) {
													const tool = p.toolId || (p.kind === 'toolInvocationSerialized' ? 'tool' : null);
													if (!tool) continue;
													const inv = String(p.invocationMessage?.value ?? p.invocationMessage ?? '');
													const res = JSON.stringify(p.resultDetails ?? p.toolSpecificData ?? p.pastTenseMessage ?? '');
													ev.push({ query: inv, intent: q + ' ' + inv, tool, result: res });
												}
											}
											return ev;
										}
										
										function parseCopilotJsonl(t) {
											let st = {};
											for (const l of t.split('\n')) {
												if (!l.trim()) continue;
												let o;
												try { o = JSON.parse(l); } catch { continue; }
												if (o.kind === 0) { st = o.v; continue; }
												const k = o.k || [];
												let p = st;
												for (const x of k.slice(0, -1)) p = p?.[x];
												const last = k[k.length - 1];
												if (p == null) continue;
												if (o.kind === 1) { last === undefined ? st = o.v : p[last] = o.v; }
												else if (o.kind === 2) { const a = last === undefined ? st : p[last]; if (Array.isArray(a)) a.push(...o.v); }
												else if (o.kind === 3 && last !== undefined) delete p[last];
											}
											return parseCopilot(st);
										}
										
										function detect(t) {
											try {
												const o = JSON.parse(t.split('\n')[0]);
												if (o.kind === 0 && o.v) return 'copilot-jsonl';
												if (o.message || o.type === 'user' || o.type === 'assistant') return 'claude-code';
											} catch {}
											try {
												const o = JSON.parse(t);
												if (o.requests) return 'copilot-json';
											} catch {}
											return 'claude-code';
										}
										
										function parseLog(text, fmt = 'auto') {
											const t = text.trim();
											if (fmt === 'auto') fmt = detect(t);
											const f = {
												'claude-code': () => parseClaudeJsonl(t),
												'cowork': () => parseClaudeJsonl(t),
												'copilot-jsonl': () => parseCopilotJsonl(t),
												'copilot-json': () => parseCopilot(JSON.parse(t))
											}[fmt];
											return { fmt, events: f() };
										}
										
										const SEARCH = /^(Read|Grep|Glob|WebSearch|WebFetch|mcp__|read_|grep_|file_search|semantic_search|fetch_|copilot_(find|read|list|fetch))/i;
										const L = 157.08, P = 'M10 60A50 50 0 0 1 110 60';
										
										document.querySelectorAll('.g').forEach(d => {
												const { k, c, t } = d.dataset;
												d.innerHTML = `<div class="gt">${t}</div><svg viewBox="0 0 120 72"><path d="${P}" fill="none" stroke="#222a42" stroke-width="10"/><path id="a-${k}" d="${P}" fill="none" stroke="${c}" stroke-width="10" stroke-dasharray="0 ${L}"/><line id="n-${k}" x1="60" y1="60" x2="60" y2="20" stroke="#fff" stroke-width="2" stroke-linecap="round" transform="rotate(-90 60 60)"/><circle cx="60" cy="60" r="4" fill="#fff"/></svg><div class="gv" id="m-${k}" style="color:${c}">0 tok</div>`;
										});
										
										const K = ['w1', 'w2', 'w3', 'w4', 'keep'];
										
										function renderGauges(o) {
											for (const k of ['w1', 'w2', 'w3', 'w4', 'comp']) {
												const val = o[k] || 0;
												$('m-' + k).textContent = val.toLocaleString() + ' tok';
												const f = o.total ? Math.min(1, val / o.total) : 0;
												$('a-' + k).setAttribute('stroke-dasharray', `${f * L} ${L}`);
												$('n-' + k).setAttribute('transform', `rotate(${-90 + f * 180} 60 60)`);
											}
											const sum = (o.w1 || 0) + (o.w2 || 0) + (o.w3 || 0) + (o.w4 || 0) + (o.comp || 0);
											$('total').textContent = sum.toLocaleString() + ' tok' + (o.total ? `（全体 ${o.total.toLocaleString()} tok の ${(sum / o.total * 100).toFixed(1)}%）` : '');
										}
										
										function run() {
											const v = {};
											for (const k of K) {
												v[k] = +$('s-' + k).value;
												$('v-' + k).textContent = v[k].toFixed(2);
											}
											if (LIVE_MODE || !MODEL) return;
											let ev = ALL;
											if ($('only').checked) {
												const f = ev.filter(e => SEARCH.test(e.tool));
												if (f.length) ev = f;
											}
											const o = analyze(ev, v, v.keep, MODEL);
											renderGauges(o);
											$('ctype').textContent = Object.entries(o.by).filter(([, val]) => val).map(([k, val]) => `${k}: ${val} tok`).join(' / ');
										}
										
										async function rebuild() {
											const my = ++TOK;
											MODEL = MODELS[$('model').value] || MODELS.bigram;
											ALL = await prepare(RAW, MODEL);
											if (my !== TOK) return;
											$('st').textContent = `${INFO} ／ ${MODEL.label}`;
											run();
										}
										
										function setLog(r, label) {
											LIVE_MODE = false;
											RAW = r.events;
											INFO = `${label}${r.fmt} / ${r.events.length} イベント`;
											return rebuild();
										}
										
										async function load() {
											const f = $('file').files.item(0);
											if (!f) return;
											try {
												await setLog(parseLog(await f.text(), $('fmt').value), '');
											} catch (e) {
												$('st').textContent = '読込失敗: ' + e.message;
											}
										}
										
										$('file').onchange = load;
										$('fmt').onchange = load;
										$('only').onchange = run;
										for (const k of K) $('s-' + k).oninput = run;
										
										function applyMcpStats(data) {
											if (!data) return;
											LIVE_MODE = true;
											const b = data.breakdown || { w1: 0, w2: 0, w3: 0, w4: 0, comp: 0 };
											renderGauges({
													w1: b.w1 || 0,
													w2: b.w2 || 0,
													w3: b.w3 || 0,
													w4: b.w4 || 0,
													comp: b.comp || 0,
													total: data.totalRawTokens || 0
											});
											$('ctype').textContent = `MCP Live 累計: 実行 ${data.totalCalls || 0}回 / W1キャッシュヒット ${data.cacheHits || 0}回`;
											$('mcp-st').textContent = `🟢 MCP Live 監視中（最終更新: ${new Date().toLocaleTimeString()} / 累計削減: ${(data.totalSavedTokens || 0).toLocaleString()} tok）`;
											const logs = Array.isArray(data.history) ? data.history.slice().reverse().slice(0, 8) : Array();
											$('mcp-log').innerHTML = logs.map(h => `<div>[${h.time || ''}] <b>${h.mode}</b> | "${h.query}" → ${h.rawTokens} tok → ${h.prunedTokens} tok (<b>-${h.savedTokens} tok</b>)</div>`).join('');
										}
										
										function startLiveStream() {
											try {
												const es = new EventSource(API_BASE + '/api/mcp-stream');
												es.onmessage = e => {
													try {
														const d = JSON.parse(e.data);
														if (d && d.totalCalls > 0) applyMcpStats(d);
													} catch {}
												};
											} catch {}
											fetch(API_BASE + '/api/mcp-stats').then(r => r.ok ? r.json() : null).then(d => {
													if (d && d.totalCalls > 0) applyMcpStats(d);
											}).catch(() => {});
										}
										
										$('btn-reg').onclick = async () => {
											$('mcp-st').textContent = '⏳ Claude Code / Cowork / Copilot へ一括登録中...';
											try {
												const r = await fetch(API_BASE + '/api/register-tools', {
														method: 'POST',
														headers: { 'Content-Type': 'application/json' },
														body: JSON.stringify({ projectDir: $('proj-dir').value.trim() })
												});
												const res = await r.json();
												if (!r.ok) throw new Error(res.error || '登録失敗');
												$('mcp-st').textContent = '✅ 3ツール登録完了！プロンプト窓で /tokencat を実行できます（Live監視ON）';
												$('mcp-log').innerHTML = res.registered.map(p => `<div>✔ ${p}</div>`).join('') + $('mcp-log').innerHTML;
												startLiveStream();
											} catch (e) {
												$('mcp-st').textContent = '❌ サーバー未起動（start.bat または node serve.mjs を起動してください）: ' + e.message;
											}
										};
										
										$('btn-test').onclick = async () => {
											$('mcp-st').textContent = '⏳ mcp-server.mjs へ擬似テストリクエスト送信中...';
											try {
												const r = await fetch(API_BASE + '/api/test-mcp', {
														method: 'POST',
														headers: { 'Content-Type': 'application/json' },
														body: JSON.stringify({ projectDir: $('proj-dir').value.trim() })
												});
												const res = await r.json();
												if (!r.ok) throw new Error(res.error || 'テスト失敗');
												applyMcpStats(res.stats);
											} catch (e) {
												$('mcp-st').textContent = '❌ サーバー未起動（start.bat または node serve.mjs を起動してください）: ' + e.message;
											}
										};
										
										$('btn-reset').onclick = async () => {
											await fetch(API_BASE + '/api/mcp-stats', { method: 'DELETE' }).catch(() => {});
											$('mcp-log').innerHTML = '';
											renderGauges({ w1: 0, w2: 0, w3: 0, w4: 0, comp: 0, total: 0 });
											$('mcp-st').textContent = '🧹 統計をリセットしました';
										};
										
										window.triggerTokenCatRebuild = rebuild;
										$('model').innerHTML = Object.values(MODELS).map(m => `<option value="${m.id}">類似度: ${m.label}</option>`).join('');
										$('model').onchange = rebuild;
										
										setLog(parseLog(SAMPLE_INLINE, 'auto'), 'サンプルログ（自動読込）: ');
										startLiveStream();
										

