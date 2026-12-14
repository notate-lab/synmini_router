# SynMini-CLM v6 KV-Cache Aware Router Server

入力テキストの特徴語抽出・文脈圧縮・KVキャッシュヒット予測を行い、最適な後段LLMサーバー・AIエージェント・DBへ振り分ける軽量ルーターサーバーです。

## 1. ディレクトリ構成
- `model_bundle.json`: 学習済みv6重み・語彙・同義語辞書
- `routing_config.yaml`: 振り分け先（サーバーURL・エージェント・DB）設定
- `router_engine.py`: NumPy推論エンジン ＋ SQLite WAL KVキャッシュ台帳ルーター
- `server.py`: FastAPI REST APIサーバー ＆ Webデモ配信
- `index.html`: ブラウザ確認用フロントエンドUI
- `ARCHITECTURE.md`: モデル内部構造・KVキャッシュ設計書
- `Dockerfile`: Dockerコンテナ常駐起動用設定
- `k8s-deployment.yaml`: Kubernetes デプロイ用マニフェスト（Deployment + Service）

## 2. 起動方法

### A. Python環境で直接起動する場合
```bash
pip install -r requirements.txt
python server.py
```

### B. Docker コンテナで常駐起動する場合
`--restart unless-stopped` を指定することで、サーバー再起動時も自動でバックグラウンド常駐します。
```bash
docker build -t synmini-router:latest .
docker run -d --name synmini-router --restart unless-stopped -p 8000:8000 -v \$(pwd)/routing_config.yaml:/app/routing_config.yaml synmini-router:latest
```

### C. Kubernetes（k8s）上で動かす場合
`routing_config.yaml` を ConfigMap として登録し、マニフェストを適用します。

```bash
# 1. コンテナイメージのビルド（レジストリを使う場合はタグ付けして push）
docker build -t synmini-router:latest .

# 2. 設定ファイル（routing_config.yaml）を ConfigMap として登録
kubectl create configmap synmini-routing-config --from-file=routing_config.yaml

# 3. Deployment と Service の適用
kubectl apply -f k8s-deployment.yaml
```

#### k8s 上で `routing_config.yaml` を更新する手順
```bash
# ConfigMap を更新
kubectl create configmap synmini-routing-config --from-file=routing_config.yaml -o yaml --dry-run=client | kubectl apply -f -

# Pod 内の設定リロード（またはロールアウト再起動）
kubectl rollout restart deployment/synmini-router
```

## 3. API 仕様
- **ルーティング実行 (`POST /route`)**
  ```bash
  curl -X POST http://localhost:8000/route -H "Content-Type: application/json" -d '{"text": "問い合わせ文..."}'
  ```
- **設定の動的リロード (`POST /reload`)**
  ```bash
  curl -X POST http://localhost:8000/reload
  ```
