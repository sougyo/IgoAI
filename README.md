# IgoAI — 9路盤囲碁 深層Q学習（Haskell 実装）

深層Q学習（DQN）で囲碁を学習するアプリケーションです。  
機械学習ライブラリを使わず、畳み込みニューラルネットワークの順伝播・逆伝播・Adam オプティマイザをすべて Haskell で実装しています。コードを読んで仕組みを理解することを目的の一つとしています。

## 特徴

- **ブラックボックスなし** — Conv2D・Dense の逆伝播、Adam オプティマイザをゼロから実装
- **純粋関数優先** — 数値計算・囲碁ルールは純粋関数で記述。IO は学習ループと乱数生成のみ
- **高速配列** — `Data.Vector.Unboxed` を全面使用。ST モナドで可変演算を行いリストを避ける
- **中断・再開** — Ctrl+C でいつでも中断してチェックポイント保存。次回そこから再開可能

## ネットワーク構成

```
Input: 9×9×1  （盤面: 1=黒石, -1=白石, 0=空）
  │
  ▼ Conv2D(3×3, 48フィルタ, same) + ReLU
  9×9×48
  │
  ▼ Dropout
  │
  ▼ Conv2D(3×3, 48フィルタ, same) + ReLU
  9×9×48
  │
  ▼ MaxPool2D(2×2, stride=2)
  4×4×48
  │
  ▼ Dropout
  │
  ▼ Flatten
  768
  │
  ▼ Dense(512) + ReLU
  512
  │
  ▼ Dropout
  │
  ▼ Dense(81)  ← 盤上81手のQ値（線形出力）
  81
```

## ビルド・実行

### 必要環境

- GHC 9.4 以上（推奨: 9.6）
- cabal-install 3.0 以上

```bash
# ビルド
cabal build

# または直接実行
cabal run IgoAI -- <コマンド>
```

### 使い方

```
IgoAI train [checkpoint.bin]  -- 学習開始 / 再開
IgoAI play  [checkpoint.bin]  -- AI と対局（あなた=黒番）
IgoAI demo  [checkpoint.bin]  -- AI 同士の自動対局デモ
```

チェックポイントファイルを省略した場合は `checkpoint.bin` を使用します。

### 学習

```bash
cabal run IgoAI -- train my_model.bin
```

- 学習中は 10 エピソードごとに ε・バッファサイズ・総ステップ数を表示します
- **Ctrl+C** を押すといつでも中断し、チェックポイントを保存します
- 次回同じコマンドを実行すると自動的に再開します
- 1000 エピソードごとに自動保存されます

```
[Train] チェックポイントから再開 (episode=1000)
[Train] 学習開始。Ctrl+C で中断・保存します。
[Train] バッファ容量=5000 ウォームアップ=200
[Ep 1010] ε=0.123 buf=4823 steps=12453
...
```

### 対局

```bash
cabal run IgoAI -- play my_model.bin
```

あなたが黒番、AI が白番です。

```
入力形式:
  5 E   → 5行目・E列（行番号1-9 + 列文字A-I）
  5 5   → 5行目・5列（行番号1-9 + 列番号1-9）
  pass  → パス
```

盤面の表示例：

```
   A B C D E F G H I
 9 . . . . . . . . .
 8 . . . . . . . . .
 7 . . . . . . . . .
 6 . . . . . . . . .
 5 . O . . X . . . .   ← X=黒, O=白, .=空
 4 . . . . . . . . .
 3 . . . . . . . . .
 2 . . . . . . . . .
 1 . . . . . . . . .
```

## アルゴリズム

### 深層Q学習（DQN）

1. **行動選択（ε-グリーディ）**: 確率 ε でランダムな合法手を選択、確率 1-ε で Q 値最大の合法手を選択。違法手はマスクして除外。
2. **経験再生（Replay Buffer）**: 遷移 `(状態, 行動, 報酬, 次状態, 終局)` を循環バッファに蓄積し、ミニバッチをランダムサンプリング。
3. **TD ターゲット**: `y = r + γ * max_a' Q̂(s', a')` （終局なら `y = r`）。ターゲットネットワーク Q̂ を定期的にオンラインネットワークにコピーして学習を安定化。
4. **損失**: MSE `(y - Q(s, a))²` を最小化。選択した行動の Q 値のみ勾配を流す。
5. **重み更新**: Adam オプティマイザ（β₁=0.9, β₂=0.999, ε=1e-8）。

### 自己対戦設定

- エージェントは **黒番**を担当
- 白番は**ランダムプレイヤー**（任意の合法手から一様ランダムに選択）
- 報酬: ゲーム終了時 +1（黒勝ち）/ -1（白勝ち）、それ以外 0
- 地計算: 区域スコア + 取り石数 + コミ 6.5（白）

## ファイル構成

```
IgoAI/
├── IgoAI.cabal
├── cabal.project
├── README.md
├── .gitignore
├── src/
│   ├── Go/
│   │   ├── Types.hs        # Stone / Pos / Color の基本型
│   │   ├── Board.hs        # 盤面（Unboxed Vector）・グループ探索（BFS）
│   │   └── Rules.hs        # 合法手・取り・コウ・地計算
│   ├── Neural/
│   │   ├── Tensor.hs       # Tensor3 (HWC) / Tensor1 型と基本演算
│   │   ├── Activation.hs   # ReLU と逆伝播
│   │   ├── Layer.hs        # Conv2D・MaxPool・Dense・Dropout の順・逆伝播
│   │   ├── Network.hs      # ネットワーク全体の順・逆伝播
│   │   └── Optimizer.hs    # Adam オプティマイザ
│   ├── RL/
│   │   ├── ReplayBuffer.hs # 経験再生バッファ（循環バッファ）
│   │   └── DQN.hs          # DQN エージェント・学習ループ
│   └── Checkpoint.hs       # Data.Binary によるバイナリ保存/読み込み
└── app/
    └── Main.hs             # train / play / demo エントリポイント
```

## 依存ライブラリ

| パッケージ | 用途 |
|---|---|
| `vector` | `Data.Vector.Unboxed` — 高速な不変・可変配列 |
| `random` | 乱数生成（ε-グリーディ探索・Dropout マスク・重み初期化） |
| `containers` | `Data.Set` — 囲碁のグループ・呼吸点計算 |
| `binary` | `Data.Binary` — チェックポイントのバイナリシリアライズ |
| `bytestring` | `Data.ByteString.Lazy` — バイナリ I/O |
| `directory` | ファイル存在確認 |

## 実装メモ

### テンソルレイアウト

3次元テンソルは **HWC レイアウト**（高さ × 幅 × チャネル）で格納します。  
インデックス: `h * W * C + w * C + c`

### He 初期化

ReLU ネットワーク向けの重み初期化。Box-Muller 変換で正規分布サンプルを生成し、標準偏差 `√(2 / fan_in)` でスケーリングします。

### 逆ドロップアウト（Inverted Dropout）

訓練時に保持されたニューロンを `1 / keepProb` でスケーリングし、推論時はそのまま通過させます。これにより推論時の追加処理が不要になります。

### Conv2D 逆伝播

```
dKernel[kh,kw,ci,co] = Σ_{h,w} dOut[h,w,co] × input_padded[h+kh, w+kw, ci]
dBias[co]            = Σ_{h,w} dOut[h,w,co]
dInput_padded        = dOut を「転置畳み込み」相当で逆伝播
dInput               = dInput_padded からパディングを除去
```

## 性能について

純粋 Haskell の畳み込み演算は BLAS 最適化実装と比較して遅く、WSL2 環境で約 3〜5 秒/エピソードです。本格的な棋力習得には数時間〜数日の継続学習が必要です。

BLAS を使った高速化や、より大きなバッファ・バッチサイズによる学習安定化は `defaultConfig`（`src/RL/DQN.hs`）のパラメータを調整することで試せます。
