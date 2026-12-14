# SynMini GKE Validation Kit

synmini_router を用いて、GKE上で複数DB Pod・複数Agent Podとのルーティングを検証する独立パッケージです。

## 構成

- SynMini Router: 1 Pod（既存リポジトリの `server.py` / `router_engine.py` / `model_bundle.json` を利用）
- DB: 3 Pod（sales-db / customer-db / documents-db）。各Podは独立したSQLiteファイルとPVCを持つ
- 擬似Agent: 3 Pod（sales-agent / customer-agent / documents-agent）
- Kubernetes Service: 全PodをClusterIPで公開。外部公開はしない
- GPU不要。CPUのみ
- ルーティング結果を実際のDB・Agent呼び出しにつなぐ検証クライアント `scripts/run_workflow.py` を同梱

合計7 Podです。AgentはLLMを呼ばず、受け取ったDB検索結果に対して固定ロジックで処理します。

## ディレクトリ

```text
synmini-gke-validation/
├── config/routing_config.yaml
├── db-service/{app.py,requirements.txt,Dockerfile}
├── agent-service/{app.py,requirements.txt,Dockerfile}
├── k8s/{namespace.yaml,configmap.yaml,db.yaml,agents.yaml,router.yaml}
├── scripts/{build-and-push.sh,deploy.sh,run_workflow.py,port-forward.sh}
└── README.md
```

## 前提

- KubernetesクラスタとしてGKE Autopilotを利用でき、コンテナイメージをArtifact Registryに格納できる環境であること
-  `gcloud`, `kubectl`, `docker`, `git`, `python3` が使えること
- `gcloud auth configure-docker REGION-docker.pkg.dev` 済みであること（ビルドスクリプトが実行）


## 1. GKEとArtifact Registry

Google Cloud ConsoleでAutopilotクラスタを作成し、同じリージョンにArtifact RegistryのDockerリポジトリ `synmini-validation` を作成します。

Cloud Shellでクラスタ接続：

```bash
gcloud container clusters get-credentials CLUSTER_NAME --region REGION --project PROJECT_ID
```

## 2. イメージのビルド・Push

このパッケージをCloud Shellへ置き、ルートディレクトリで実行します。

```bash
export PROJECT_ID="your-project-id"
export REGION="asia-northeast1"
export AR_REPO="synmini-validation"
bash scripts/build-and-push.sh
```

Routerのソースはビルド時に `https://github.com/notate-lab/synmini_router.git` の既存mainブランチから一時取得します。既存リポジトリへの書き込み・変更は行いません。Routerの学習済み `model_bundle.json` もビルドコンテキストに含めます。

## 3. デプロイ

```bash
export PROJECT_ID="your-project-id"
export REGION="asia-northeast1"
export AR_REPO="synmini-validation"
bash scripts/deploy.sh
```

DBは各Pod専用のPVCにSQLiteを保存します。SQLiteファイルをPod間で共有しません。DBのサンプルデータは初回起動時にSQLiteへ投入されます。

## 4. 動作確認

別のCloud Shellターミナルで：

```bash
bash scripts/port-forward.sh
```

さらに別ターミナルで：

```bash
python3 -m pip install requests
python3 scripts/run_workflow.py \
  --router http://127.0.0.1:8000 \
  --sales-db http://127.0.0.1:8101 \
  --customer-db http://127.0.0.1:8102 \
  --documents-db http://127.0.0.1:8103 \
  --sales-agent http://127.0.0.1:8201 \
  --customer-agent http://127.0.0.1:8202 \
  --documents-agent http://127.0.0.1:8203 \
  --text "顧客Aの昨年度の売上推移を分析して"
```

このテストクライアントは次の順で実行します。

1. SynMini `/route` に質問を送る
2. `routing_decision.target_db` と `agent_name` を読む
3. 対応するDB Podの `/query` を呼び出す
4. 対応するAgent Podの `/execute` にDB結果を渡す
5. Routerの判定・DB検索結果・Agent結果を表示する

## 5. ログ・状態確認

```bash
kubectl get pods -n synmini
kubectl get svc -n synmini
kubectl get pvc -n synmini
kubectl logs -n synmini deploy/synmini-router
```

## 注意点と検証範囲

- Routerの既存 `/route` はルーティング判断を返すAPIであり、DBやAgentを自動呼び出しするAPIではありません。このパッケージの `run_workflow.py` が、その判断に従って呼び出す薄い実行クライアントです。Routerの推論エンジン自体は変更しません。
- 現行Routerは各候補をスコアリングして最良の1ターゲットを返します。この検証では1要求につきDB 1つ・Agent 1つを実行します。複数DBを同時検索するマルチルート実行は別の拡張です。
- `routing_config.yaml` のdomain_tagsと各targetは検証用の仮設定です。モデルの出力語彙に応じて選択精度が変わるため、最初は `all_candidates` と `routing_decision` を確認してください。
- サンプルDBは架空データです。実データや個人情報を投入しないでください。
- `kubectl port-forward` は検証用です。本番公開では認証・TLS・IAM・NetworkPolicy等を別途設計してください。
- PVCは各DB 1Giの例です。検証用であり、本番容量設計ではありません。
- Routerのモデルロード時のメモリ使用量はモデルサイズと実測に基づき調整してください。Manifestのメモリ値は初期検証用です。

## 削除

```bash
kubectl delete namespace synmini
```

PVCもNamespace削除で削除されます。必要なデータを残す場合は事前にバックアップしてください。
