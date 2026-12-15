# 道路損傷セグメンテーションアプリ

SegFormer を使って、道路画像からひび割れ（Crack）とポットホール（Pothole）を検出する Windows 向けデスクトップアプリです。

![Screenshot](image.png)

## 仕組み

1. **道路領域の抽出**：ADE20K で学習済みの SegFormer で道路部分を検出します。
2. **損傷の検出**：ファインチューニングした SegFormer で、ひび割れとポットホールを検出します。
3. 道路以外の検出結果は除外し、道路面積に対する損傷の割合（%）を表示します。

| 色 | クラス |
|----|--------|
|  赤 | ひび割れ（Crack） |
|  青 | ポットホール（Pothole） |

## 主な機能

- 複数画像の一括処理（処理中も画面は固まりません）
- 結果表示の切り替え、道路領域の表示、オーバーレイの透明度調整
- 損傷割合の表示、損傷がある画像には ⚠ マーク
- 結果画像の保存（1枚ずつ / まとめて）

## 必要環境

- Windows 10 / 11
- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## セットアップ

```powershell
git clone https://github.com/bamboo51/Infra-DSC-Simple-App.git
cd Infra-DSC-Simple-App
uv sync
```

`weights/` フォルダに以下のモデルファイルを置いてください。

```
weights/
├── segformer-b0-ade20k.onnx
├── segformer-b0-ade20k.onnx.data
├── segformer-b0-finetune.onnx
└── segformer-b0-finetune.onnx.data
```

> ⚠ `.onnx` ファイルの名前だけを変更しないでください。`.onnx` の中に `.data` のファイル名が保存されているため、読み込めなくなります。名前を変える場合はモデルを再エクスポートしてください。

## 実行

```powershell
uv run python app.py
```

## ショートカットキー

| キー | 操作 |
|------|------|
| Ctrl + O | 画像を開く |
| Ctrl + S | 選択中の結果を保存 |
| Delete | 選択中の画像を削除 |
| Space | 元画像 / 結果の切り替え |
| R | 道路領域の表示切り替え |

## テスト

ビルド前に次のコマンドで確認できます。

```powershell
uv run ruff check .
uv run ruff format --check .
uv run python test_model.py            # パイプラインのテスト（モデル不要）
uv run python scripts/check_models.py  # すべてのモデルが読み込めるか確認
uv run python app.py --self-test       # 2つのモデルで推論できるか確認（成功時は終了コード 0）
```

## ビルド（exe の作成）

```powershell
uv run pyinstaller app.spec --noconfirm
```

`dist/app/app.exe` が作成されます。配布するときは `dist/app` フォルダごと渡してください。

## CI/CD

GitHub Actions（`.github/workflows/ci.yml`）で以下を自動で実行します。

- **push / プルリクエスト時**：Lint、テスト、モデル確認、Windows 向けビルド、exe のセルフテスト
- **`v*` タグの push 時**：GitHub Release を作成し、ビルド済み zip を添付

```powershell
git tag v0.1.0
git push origin v0.1.0
```

## ファイル構成

```
app.py                   # GUI（Tkinter）
model.py                 # 推論パイプライン（道路抽出 → 損傷検出）
test_model.py            # パイプラインのテスト
scripts/check_models.py  # モデル読み込みチェック
app.spec                 # PyInstaller 設定
weights/                 # ONNX モデル
```