-- | DQN ネットワーク全体の定義。
--   アーキテクチャ:
--     Input: 9x9x1
--     Conv2D(3x3, 48) + ReLU → 9x9x48
--     Dropout
--     Conv2D(3x3, 48) + ReLU → 9x9x48
--     MaxPool(2x2, stride=2) → 4x4x48
--     Dropout
--     Flatten → 768
--     Dense(512) + ReLU → 512
--     Dropout
--     Dense(81) → 81  (Q値、線形出力)
{-# LANGUAGE RecordWildCards #-}
{-# OPTIONS_GHC -Wno-deprecations #-}
module Neural.Network
  ( NetworkWeights(..)
  , NetworkGrads(..)
  , NetworkCache(..)
  , initNetwork
  , networkForward
  , networkForwardInfer
  , networkBackward
  , applyGrads
  , addGrads
  , scaleGrads
  , copyWeights
  ) where

import qualified Data.Vector.Unboxed as V
import System.Random (StdGen, split)
import Neural.Tensor
import Neural.Activation
import Neural.Layer

-- ============================================================
-- ネットワーク全体の重み
-- ============================================================

data NetworkWeights = NetworkWeights
  { nwConv1  :: !ConvWeights   -- 3x3, Ci=1,  Co=48
  , nwConv2  :: !ConvWeights   -- 3x3, Ci=48, Co=48
  , nwDense1 :: !DenseWeights  -- 768 → 512
  , nwDense2 :: !DenseWeights  -- 512 → 81
  } deriving (Show, Eq)

-- ============================================================
-- ネットワーク全体の勾配（重みと同じ構造）
-- ============================================================

data NetworkGrads = NetworkGrads
  { ngConv1  :: !ConvGrads
  , ngConv2  :: !ConvGrads
  , ngDense1 :: !DenseGrads
  , ngDense2 :: !DenseGrads
  } deriving (Show, Eq)

-- ============================================================
-- 順伝播キャッシュ（逆伝播に必要な全中間値）
-- ============================================================

data NetworkCache = NetworkCache
  { nc1ConvInput  :: !Tensor3           -- Conv1 の入力
  , nc1ConvOut    :: !Tensor3           -- Conv1+ReLU の出力
  , nc1ConvCache  :: !ConvCache
  , nc1DropMask   :: !(V.Vector Double) -- Dropout1 のマスク
  , nc2ConvInput  :: !Tensor3           -- Conv2 の入力
  , nc2ConvOut    :: !Tensor3           -- Conv2+ReLU の出力
  , nc2ConvCache  :: !ConvCache
  , ncPoolCache   :: !MaxPoolCache
  , nc2DropMask   :: !(V.Vector Double) -- Dropout2 のマスク
  , ncPoolOut     :: !Tensor3           -- Dropout2 適用後（= Flatten 入力）
  , ncFlattenShape :: !(Int, Int, Int)  -- Flatten 前の形状
  , ncDense1Input :: !Tensor1           -- Dense1 の入力
  , ncDense1Out   :: !Tensor1           -- Dense1+ReLU の出力
  , ncDense1Cache :: !DenseCache
  , nc3DropMask   :: !(V.Vector Double) -- Dropout3 のマスク
  , ncDense2Input :: !Tensor1           -- Dense2 の入力
  , ncDense2Cache :: !DenseCache
  }

-- ============================================================
-- 重みの初期化
-- ============================================================

-- | ネットワーク全体の重みを He 初期化で生成
initNetwork :: StdGen -> NetworkWeights
initNetwork gen =
  let (g1, g2) = split gen
      (g3, g4) = split g2
      (g5, g6) = split g3
      (g7, _ ) = split g4
      conv1    = initConvWeights g5 3 3 1  48
      conv2    = initConvWeights g6 3 3 48 48
      dense1   = initDenseWeights g7 768 512
      dense2   = initDenseWeights g1 512 81
  in NetworkWeights conv1 conv2 dense1 dense2

-- ============================================================
-- 順伝播（訓練モード：Dropout あり）
-- ============================================================

-- | 訓練用順伝播。乱数列からドロップアウトマスクを生成する。
networkForward :: NetworkWeights
               -> [Double]        -- ^ 訓練用一様乱数（dropout マスク生成用）
               -> Double          -- ^ dropout 保持確率
               -> Tensor3         -- ^ 入力: 9x9x1
               -> (Tensor1, NetworkCache)
networkForward NetworkWeights{..} rands keepProb input =
  let
    -- ---- Layer 1: Conv2D + ReLU ----
    (conv1Out, conv1Cache) = conv2dForward nwConv1 input
    relu1Out = applyRelu conv1Out

    -- ---- Layer 2: Dropout ----
    n1 = t3Size relu1Out
    (rands1, rands') = splitAt n1 rands
    (drop1Out, drop1Mask) = dropoutApply True keepProb (V.fromList rands1) relu1Out

    -- ---- Layer 3: Conv2D + ReLU ----
    (conv2Out, conv2Cache) = conv2dForward nwConv2 drop1Out
    relu2Out = applyRelu conv2Out

    -- ---- Layer 4: MaxPool 2x2 ----
    (poolOut, poolCache) = maxPool2dForward 2 2 2 2 relu2Out

    -- ---- Layer 5: Dropout ----
    n2 = t3Size poolOut
    (rands2, rands'') = splitAt n2 rands'
    (drop2Out, drop2Mask) = dropoutApply True keepProb (V.fromList rands2) poolOut

    -- ---- Layer 6: Flatten ----
    flatShape = (t3H drop2Out, t3W drop2Out, t3C drop2Out)
    flat = flattenForward drop2Out

    -- ---- Layer 7: Dense(512) + ReLU ----
    (dense1Out, dense1Cache) = denseForward nwDense1 flat
    relu3Out = t1Map relu dense1Out

    -- ---- Layer 8: Dropout（Tensor1 版）----
    n3 = t1N relu3Out
    (rands3, _) = splitAt n3 rands''
    (drop3Out, drop3Mask) = dropoutApply1 True keepProb (V.fromList rands3) relu3Out

    -- ---- Layer 9: Dense(81) ----（線形: Q値）
    (dense2Out, dense2Cache) = denseForward nwDense2 drop3Out

    cache = NetworkCache
      { nc1ConvInput   = input
      , nc1ConvOut     = conv1Out   -- ReLU 前（逆伝播で使用）
      , nc1ConvCache   = conv1Cache
      , nc1DropMask    = drop1Mask
      , nc2ConvInput   = drop1Out
      , nc2ConvOut     = conv2Out
      , nc2ConvCache   = conv2Cache
      , ncPoolCache    = poolCache
      , nc2DropMask    = drop2Mask
      , ncPoolOut      = drop2Out
      , ncFlattenShape = flatShape
      , ncDense1Input  = flat
      , ncDense1Out    = dense1Out  -- ReLU 前
      , ncDense1Cache  = dense1Cache
      , nc3DropMask    = drop3Mask
      , ncDense2Input  = drop3Out
      , ncDense2Cache  = dense2Cache
      }
  in (dense2Out, cache)

-- ============================================================
-- 推論用順伝播（Dropout なし）
-- ============================================================

-- | 推論用順伝播。Dropout を無効化し決定論的に動作する。
networkForwardInfer :: NetworkWeights -> Tensor3 -> Tensor1
networkForwardInfer NetworkWeights{..} input =
  let (conv1Out, _) = conv2dForward nwConv1 input
      relu1Out = applyRelu conv1Out
      (conv2Out, _) = conv2dForward nwConv2 relu1Out
      relu2Out = applyRelu conv2Out
      (poolOut, _) = maxPool2dForward 2 2 2 2 relu2Out
      flat = flattenForward poolOut
      (dense1Out, _) = denseForward nwDense1 flat
      relu3Out = t1Map relu dense1Out
      (dense2Out, _) = denseForward nwDense2 relu3Out
  in dense2Out

-- ============================================================
-- 逆伝播
-- ============================================================

-- | ネットワーク全体の逆伝播。出力の勾配から全重みの勾配を計算する。
networkBackward :: NetworkCache -> Tensor1 -> NetworkGrads
networkBackward NetworkCache{..} dLoss =
  let
    -- ---- Dense2 の逆伝播 ----
    (dDense2In, grads2) = denseBackward ncDense2Cache dLoss

    -- ---- Dropout3 の逆伝播 ----
    dDrop3 = dDense2In { t1Data = V.zipWith (*) nc3DropMask (t1Data dDense2In) }

    -- ---- Dense1 逆伝播（ReLU も含む）----
    -- ReLU の逆伝播: 入力（ReLU 前）が正の場所のみ勾配を通す
    dRelu3 = dDrop3
      { t1Data = V.zipWith (\x g -> g * reluGrad x) (t1Data ncDense1Out) (t1Data dDrop3) }
    (dDense1In, grads1) = denseBackward ncDense1Cache dRelu3

    -- ---- Flatten の逆伝播 ----
    (fH, fW, fC) = ncFlattenShape
    dFlat = flattenBackward fH fW fC dDense1In

    -- ---- Dropout2 の逆伝播 ----
    dDrop2 = dropoutBackward nc2DropMask dFlat

    -- ---- MaxPool の逆伝播 ----
    dPool = maxPool2dBackward ncPoolCache dDrop2

    -- ---- Conv2 + ReLU の逆伝播 ----
    dRelu2 = dPool
      { t3Data = V.zipWith (\x g -> g * reluGrad x) (t3Data nc2ConvOut) (t3Data dPool) }
    (dConv2In, gradsConv2) = conv2dBackward nc2ConvCache dRelu2

    -- ---- Dropout1 の逆伝播 ----
    dDrop1 = dropoutBackward nc1DropMask dConv2In

    -- ---- Conv1 + ReLU の逆伝播 ----
    dRelu1 = dDrop1
      { t3Data = V.zipWith (\x g -> g * reluGrad x) (t3Data nc1ConvOut) (t3Data dDrop1) }
    (_, gradsConv1) = conv2dBackward nc1ConvCache dRelu1

  in NetworkGrads gradsConv1 gradsConv2 grads1 grads2

-- ============================================================
-- 重みの更新（外部オプティマイザから呼び出す）
-- ============================================================

-- | 重みから勾配を引いた新しい重みを返す（単純 SGD; 実際は Optimizer が使う）
applyGrads :: Double -> NetworkWeights -> NetworkGrads -> NetworkWeights
applyGrads lr nw ng = NetworkWeights
  { nwConv1  = updateConv  (nwConv1  nw) (ngConv1  ng)
  , nwConv2  = updateConv  (nwConv2  nw) (ngConv2  ng)
  , nwDense1 = updateDense (nwDense1 nw) (ngDense1 ng)
  , nwDense2 = updateDense (nwDense2 nw) (ngDense2 ng)
  }
  where
    sub a b = V.zipWith (\x g -> x - lr * g) a b
    updateConv  cw cg = cw { cwKernel = sub (cwKernel cw) (cgKernel cg)
                           , cwBias   = sub (cwBias   cw) (cgBias   cg) }
    updateDense dw dg = dw { dwW = sub (dwW dw) (dgW dg)
                           , dwB = sub (dwB dw) (dgB dg) }

-- | 勾配の加算（ミニバッチ集計用）
addGrads :: NetworkGrads -> NetworkGrads -> NetworkGrads
addGrads a b = NetworkGrads
  { ngConv1  = ConvGrads  (vadd (cgKernel (ngConv1  a)) (cgKernel (ngConv1  b)))
                          (vadd (cgBias   (ngConv1  a)) (cgBias   (ngConv1  b)))
  , ngConv2  = ConvGrads  (vadd (cgKernel (ngConv2  a)) (cgKernel (ngConv2  b)))
                          (vadd (cgBias   (ngConv2  a)) (cgBias   (ngConv2  b)))
  , ngDense1 = DenseGrads (vadd (dgW (ngDense1 a)) (dgW (ngDense1 b)))
                          (vadd (dgB (ngDense1 a)) (dgB (ngDense1 b)))
  , ngDense2 = DenseGrads (vadd (dgW (ngDense2 a)) (dgW (ngDense2 b)))
                          (vadd (dgB (ngDense2 a)) (dgB (ngDense2 b)))
  }
  where vadd = V.zipWith (+)

-- | 勾配のスカラー倍（平均化用）
scaleGrads :: Double -> NetworkGrads -> NetworkGrads
scaleGrads s ng = NetworkGrads
  { ngConv1  = ConvGrads  (vscale (cgKernel (ngConv1  ng))) (vscale (cgBias   (ngConv1  ng)))
  , ngConv2  = ConvGrads  (vscale (cgKernel (ngConv2  ng))) (vscale (cgBias   (ngConv2  ng)))
  , ngDense1 = DenseGrads (vscale (dgW (ngDense1 ng)))      (vscale (dgB (ngDense1 ng)))
  , ngDense2 = DenseGrads (vscale (dgW (ngDense2 ng)))      (vscale (dgB (ngDense2 ng)))
  }
  where vscale = V.map (* s)

-- | ウェイトをコピー（ターゲットネットワーク更新用）
copyWeights :: NetworkWeights -> NetworkWeights
copyWeights = id
