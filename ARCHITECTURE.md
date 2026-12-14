# SynMini-CLM アーキテクチャ詳細設計書（v5 / v6 統合仕様）

**SynMini-CLM（Context Language Model）** は、大規模言語モデル（LLM）や小規模言語モデル（SLM）の前段で動作する、**文脈圧縮・特徴語抽出・KVキャッシュ考慮型ルーティング（KV-Cache Aware Routing）特化型の極小ニューラルネットワーク**です。

---

## 1. システム全体アーキテクチャ図

```text
[入力テキスト]
      │
      ▼
┌───────────────────────────────────────────────────────────┐
│ 1. 前処理・トークナイザ (Subwordレス / 文字N-gramハッシュ) │
│    NFKC正規化 ─▶ チャンク分割 ─▶ 1〜3-gram & FULLハッシュ   │
└─────────────────────────────┬─────────────────────────────┘
                              │ [Batch, MaxSrcLen(32), MaxNgram(24)]
                              ▼
┌───────────────────────────────────────────────────────────┐
│ 2. SharedContextEncoder (共通文脈エンコーダ)               │
│    ・CharNgramHashEmbedding (65,536バケット, d_model=160)   │
│    ・TinyEncoderLayer × 2層 (Depthwise Conv1d + MLA + FFN) │
│    ・Shared KV Projection (d_model=160 ─▶ kv_rank=40)     │
└─────────────────────────────┬─────────────────────────────┘
                              │
             【共有圧縮KV (Shared Latent KV)】
              形状: [SeqLen(32), kv_rank(40)] (約 2.50 KB)
              ├───────────────┼───────────────┼───────────────┤
              ▼               ▼               ▼               ▼
    ┌─────────────────┐ ┌───────────┐ ┌─────────────┐ ┌───────────────┐
    │ Decoder 1:      │ │Decoder 2: │ │ Decoder 3:  │ │ 要約ベクトル   │
    │ Index Decoder   │ │ Compress  │ │ Route       │ │ Mean Pooling  │
    │ (Copy機構あり)   │ │ (Copyあり)│ │ (Copyなし)  │ │ + L2正規化    │
    └────────┬────────┘ └─────┬─────┘ └──────┬──────┘ └───────┬───────┘
             │                │              │                │
             ▼                ▼              │                ▼
     [特徴語・同義語・分野]  [圧縮重要度]      │      ┌─────────────────┐
     (RAGクエリ・索引付与)  (KEEP/DROP)      │      │ SQLite KV台帳   │
             │                               │      │ (target_kv_reg) │
             ▼                               ▼      └────────┬────────┘
    ┌─────────────────────────────────────────────────────────┴───────┐
    │ 3. KV-Cache Aware Router (YAML設定 × ノード状態ベクトル統合)      │
    │    総合スコア = w_domain × 分野確率 + w_kv × KV類似度 + w_cap × 空き容量 │
    └─────────────────────────────────┬───────────────────────────────┘
                                      ▼
               [最適ルーティング決定 (JSON出力)]
               ・後段LLMサーバー Endpoint / AIエージェント名 / 対象DB名
```

---

## 2. 主要ハイパーパラメータ（v5 vs v6）

| パラメータ | v5 仕様 | v6 仕様（現行） | 役割 |
| :--- | :--- | :--- | :--- |
| **`BUCKETS`** | `32,768` | `65,536` | 文字N-gramハッシュの埋め込みバケット数 |
| **`d_model`** | `128` | `160` | Encoder / Decoder 内部の隠れ層次元数 |
| **`kv_rank`** | `32` | `40` | MLA および共有クロスアテンションの低ランク圧縮次元数 |
| **`n_heads`** | `4` | `4` | マルチヘッドアテンションのヘッド数 |
| **`enc_layers` / `dec_layers`** | `2` / `2` | `2` / `2` | Encoder / Decoder のブロック積層数 |
| **`MAX_SRC_LEN` / `MAX_TGT_LEN`** | `24` / `8` | `32` / `8` | 入力チャンク最大長 / 出力タグ最大長 |
| **圧縮KVサイズ** | `1.50 KB / 文` | `2.50 KB / 文` | Float16保存時の1文書あたりの共有KVデータ容量 |

---

## 3. 各コンポーネントの内部構造

1. **文字N-gramハッシュ埋め込み (`CharNgramHashEmbedding`)**:
   * NFKC正規化後にチャンク分割し、`FULL:<語>` と 1〜3文字 N-gram（最大24個）を CRC32 ハッシュでバケットIDへ変換し `EmbeddingBag` で集約します。
2. **共通文脈エンコーダ (`SharedContextEncoder`)**:
   * `Depthwise Conv1d`（局所複合語結合）＋ `MLA`（低ランクKV圧縮アテンション）＋ `FFN` を2層重ね、最終的に `kv_rank=40` 次元の共有圧縮KVを出力します。
3. **3つの特化型デコーダ (`SpecializedTaskDecoder`)**:
   * `index`（特徴語・同義語・分野）、`compress`（重要度判定）、`route`（ノード・分野判定）を並列出力します。
   * 層間 Self-KV 共有（1層目のキャッシュを2層目で再利用）と、未知の固有名詞（OOV）でもコピー出力できる動的Pointer-Generatorを備えています。

---

## 4. KV-Cache Aware Routing と SQLite キャッシュ台帳の仕組み

### 4.1 SQLite に保存している KV キャッシュの実体
SQLite（`clm_kv_router.db` / WALモード）には、後段LLMのVRAM上にある数GBの生のKVテンソルではなく、**SynMini-CLM自身が生成した超軽量な圧縮表現（2.50 KB）と代理インデックス（160 Bytes）の2種類**を保存します。

1. **`routed_context_log` テーブル（`kv_blob`: 2.50 KB / 文）**:
   * `SharedContextEncoder` が出力した `shared_kv`（`[32 × 40]`）を `Float16` バイト列に変換したもの。
   * 再検索・再分類時に Encoder の再計算をスキップするための中間表現キャッシュおよび監査ログとして機能します。
2. **`target_kv_registry` テーブル（後段サーバーのKVキャッシュ代理台帳）**:
   * **`prefix_hash`（16文字）**: 正規化プレフィックス `[DOMAIN:分野] [TAGS:語1,語2,語3]` の SHA-256 ハッシュ。一致時は `EXACT_PREFIX_KV_HIT`（スコア `1.0`）と判定します。
   * **`pooled_vec`（160 Bytes）**: サーバー事前ロード文脈の `shared_kv` を時間軸平均プーリング＆L2正規化した 40次元 Float32 ベクトル。入力文ベクトルとのコサイン類似度により意味的キャッシュヒット（`SEMANTIC_KV_HIT`）を判定します。
   * **`load_ratio`**: サーバーの現在負荷率（0.0〜1.0）。

### 4.2 スコアリング数式
$$S_j = w_{	ext{domain}} \cdot P_{	ext{domain}}(j) + w_{	ext{kv}} \cdot 	ext{Hit}_{	ext{kv}}(j) + w_{	ext{cap}} \cdot (1 - 	ext{Load}_j)$$
