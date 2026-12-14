(() => {
		const style = document.createElement("style");
		style.textContent = `
		.syn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
		.syn-box { background: #0e1220; border: 1px solid #2a3350; border-radius: 8px; padding: 10px; }
		.syn-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; margin: 3px; background: rgba(56,189,248,0.15); border: 1px solid rgba(56,189,248,0.4); color: #38bdf8; }
		.syn-pill.rt { background: rgba(74,222,128,0.15); border-color: rgba(74,222,128,0.4); color: #4ade80; }
		.mcp-bar, #mcp-st, #mcp-log { display: none !important; }
		`;
		document.head.appendChild(style);
		
		// 1. 画面最上部：モデル読み込みカード
		const topCard = document.createElement("div");
		topCard.className = "card";
		topCard.innerHTML = [
		'<b>SynMini-CLM v6 モデル読込（全機能共通エンジン）</b><br>',
		'<div style="margin-top:8px;display:flex;gap:10px;align-items:center;flex-wrap:wrap">',
		'<input type="file" id="syn-file" accept=".json">',
		'<small id="syn-st" style="display:inline">model_bundle.json 未読込（読込後に類似度・推論が有効化）</small>',
		'</div>'
		].join('');
		
		const firstCard = document.querySelector(".card");
		if (firstCard && firstCard.parentNode) firstCard.parentNode.insertBefore(topCard, firstCard);
		else document.body.insertBefore(topCard, document.body.firstChild);
		
		// 2. 画面下部：単体テキストの特徴語・ルーティング検証カード
		const bottomCard = document.createElement("div");
		bottomCard.className = "card";
		bottomCard.innerHTML = [
		'<b>SynMini-CLM v6 単体テキスト推論 ＆ ルーティング検証</b>',
		'<div class="mcp-bar">',
		'<select id="syn-preset" style="width:100%;margin-bottom:6px"><option value="0">ログ #1: トークンの有効期限とリフレッシュ処理</option><option value="1">ログ #2: 東京の天気予報</option><option value="2">ログ #3: 東京駅のランチおすすめ</option><option value="3">ログ #4: リフレッシュ処理の詳細</option></select>',
		'<textarea id="syn-q" class="mcp-in" style="width:100%;min-height:64px">トークンの有効期限は expiresIn で設定する。リフレッシュ処理は refreshToken() が担当。有効期限が切れる前にトークンを更新する。</textarea>',

		'<button type="button" id="syn-btn" class="btn btn-live">特徴語・ルート推論</button>',
		'</div>',
		'<div class="syn-grid">',
		'<div class="syn-box"><small>抽出された特徴語 (Index Decoder)</small><div id="syn-tags" style="margin-top:6px">-</div></div>',
		'<div class="syn-box"><small>ルーティング先 (Route Decoder)</small><div id="syn-rt" style="margin-top:6px">-</div></div>',
		'</div>'
		].join('');
		
		// ▼ ここに compBox を追加して bottomCard の .syn-grid の直前に挿入する
		const compBox = document.createElement("div");
		compBox.className = "syn-box";
		compBox.style.marginTop = "10px";
		compBox.innerHTML = '<small>モデルへ渡された削減後テキスト (Keep Ratio 連動)</small><div id="syn-comp-txt" style="margin-top:4px;font-size:12px;color:#a7f3d0">-</div>';
		bottomCard.insertBefore(compBox, bottomCard.querySelector(".syn-grid"));
		
		const target = document.getElementById("compression-detail-root");
		if (target && target.parentNode) target.parentNode.insertBefore(bottomCard, target);
		else document.body.appendChild(bottomCard);
		
		const runInfer = () => {
			if (!window.SynMiniV6 || !window.SynMiniV6.isReady()) return;
			const rawTxt = document.getElementById("syn-q").value;
			const keepEl = document.getElementById("s-keep");
			const keepRatio = keepEl ? Number(keepEl.value) : 0.60;
			
			// TokenCat の Keep Ratio スライダー値で重要文だけを抽出（削減後の文を生成）
			const reducedTxt = window.SynMiniV6.compressText(rawTxt, keepRatio);
			const compView = document.getElementById("syn-comp-txt");
			if (compView) compView.textContent = `${reducedTxt} （${rawTxt.length}文字 → ${reducedTxt.length}文字）`;
			
			// 削減後の文を使って特徴語とルーティング先を推論
			const res = window.SynMiniV6.analyze(reducedTxt);
			if (!res) return;
			document.getElementById("syn-tags").innerHTML = res.tags.map(t => `<span class="syn-pill">${t.word} (${(t.prob * 100).toFixed(1)}%)</span>`).join("");
			document.getElementById("syn-rt").innerHTML = res.route.map(r => `<span class="syn-pill rt">${r.word} (${(r.prob * 100).toFixed(1)}%)</span>`).join("");
		};

		
		document.getElementById("syn-file").addEventListener("change", e => {
				const f = e.target.files ? e.target.files.item(0) : null;
				if (!f) return;
				const st = document.getElementById("syn-st");
				st.textContent = "読込中...";
				const rd = new FileReader();
				rd.onload = ev => {
					try {
						window.SynMiniV6.loadBundle(JSON.parse(String(ev.target.result)));
						st.textContent = "読込完了: " + f.name + "（類似度エンジン・推論ともに有効）";
						const sel = document.getElementById("model");
						if (sel) sel.value = "synmini";
						if (window.triggerTokenCatRebuild) window.triggerTokenCatRebuild();
						runInfer();
					} catch (err) {
						st.textContent = "エラー: " + err.message;
					}
				};
				rd.readAsText(f);
		});
		
		document.getElementById("syn-btn").addEventListener("click", runInfer);
		document.getElementById("s-keep")?.addEventListener("input", runInfer);
})();

