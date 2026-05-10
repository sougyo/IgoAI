-- | DQN ネットワーク全体の定義。
--   盤サイズに応じてネットワーク次元を動的に計算する。
--
--   盤サイズ bs に対するアーキテクチャ:
--     Input: bs×bs×1
--     Conv2D(3×3, 48) + ReLU → bs×bs×48
--     Dropout
--     Conv2D(3×3, 48) + ReLU → bs×bs×48
--     MaxPool(2×2, stride=2) → outH×outH×48  where outH = (bs-2)/2+1
--     Dropout
--     Flatten → flatSize  where flatSize = outH^2 * 48
--     Dense(dense1) + ReLU  where dense1 = outH^2 * 32 (最低 64)
--     Dropout
--     Dense(bs^2) → Q値（線形出力）
{-# LANGUAGE RecordWildCards #-}
{-# OPTIONS_GHC -Wno-deprecations #-}
module Neural.Network
  ( NetworkWeights(..)
  , NetworkGrads(..)
  , NetworkCache(..)
  , NetworkDims(..)
  , networkDims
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
-- ネットワーク次元の計算
-- ============================================================

-- | 盤サイズから決まるネットワーク各層の次元
data NetworkDims = NetworkDims
  { ndBoardSize  :: !Int  -- 盤サイズ bs
  , ndOutPoolH   :: !Int  -- MaxPool 後の空間サイズ = (bs-2)/2+1
  , ndFlatSize   :: !Int  -- Flatten 後のサイズ = outH^2 * 48
  , ndDense1Size :: !Int  -- Dense1 の出力サイズ = max 64 (outH^2 * 32)
  , ndDense2Size :: !Int  -- Dense2 の出力サイズ = bs^2
  } deriving (Show, Eq)

-- | 盤サイズからネットワーク次元を計算
networkDims :: Int -> NetworkDims
networkDims bs =
  let outH    = (bs - 2) `div` 2 + 1
      flatSz  = outH * outH * 48
      dense1  = max 64 (outH * outH * 32)
      dense2  = bs * bs
  in NetworkDims bs outH flatSz dense1 dense2

-- ============================================================
-- ネットワーク全体の重み
-- ============================================================

data NetworkWeights = NetworkWeights
  { nwConv1  :: !ConvWeights   -- 3x3, Ci=1,  Co=48
  , nwConv2  :: !ConvWeights   -- 3x3, Ci=48, Co=48
  , nwDense1 :: !DenseWeights  -- flatSize → dense1
  , nwDense2 :: !DenseWeights  -- dense1 → bs^2
  } deriving (Show, Eq)

-- ============================================================
-- ネットワーク全体の勾配
-- ============================================================

data NetworkGrads = NetworkGrads
  { ngConv1  :: !ConvGrads
  , ngConv2  :: !ConvGrads
  , ngDense1 :: !DenseGrads
  , ngDense2 :: !DenseGrads
  } deriving (Show, Eq)

-- ============================================================
-- 順伝播キャッシュ
-- ============================================================

data NetworkCache = NetworkCache
  { nc1ConvInput   :: !Tensor3
  , nc1ConvOut     :: !Tensor3           -- ReLU 前
  , nc1ConvCache   :: !ConvCache
  , nc1DropMask    :: !(V.Vector Double)
  , nc2ConvInput   :: !Tensor3
  , nc2ConvOut     :: !Tensor3           -- ReLU 前
  , nc2ConvCache   :: !ConvCache
  , ncPoolCache    :: !MaxPoolCache
  , nc2DropMask    :: !(V.Vector Double)
  , ncPoolOut      :: !Tensor3
  , ncFlattenShape :: !(Int, Int, Int)
  , ncDense1Input  :: !Tensor1
  , ncDense1Out    :: !Tensor1           -- ReLU 前
  , ncDense1Cache  :: !DenseCache
  , nc3DropMask    :: !(V.Vector Double)
  , ncDense2Input  :: !Tensor1
  , ncDense2Cache  :: !DenseCache
  }

-- ============================================================
-- 重みの初期化
-- ============================================================

-- | ネットワーク全体の重みを He 初期化で生成。盤サイズを引数で受け取る。
initNetwork :: StdGen -> Int -> NetworkWeights
initNetwork gen bs =
  let nd       = networkDims bs
      (g1, g2) = split gen
      (g3, g4) = split g2
      (g5, g6) = split g3
      (g7, _ ) = split g4
      conv1    = initConvWeights g5 3 3 1  48
      conv2    = initConvWeights g6 3 3 48 48
      dense1   = initDenseWeights g7 (ndFlatSize nd) (ndDense1Size nd)
      dense2   = initDenseWeights g1 (ndDense1Size nd) (ndDense2Size nd)
  in NetworkWeights conv1 conv2 dense1 dense2

-- ============================================================
-- 順伝播（訓練モード）
-- ============================================================

networkForward :: NetworkWeights
               -> [Double]
               -> Double
               -> Tensor3
               -> (Tensor1, NetworkCache)
networkForward NetworkWeights{..} rands keepProb input =
  let
    (conv1Out, conv1Cache) = conv2dForward nwConv1 input
    relu1Out = applyRelu conv1Out
    n1 = t3Size relu1Out
    (rands1, rands') = splitAt n1 rands
    (drop1Out, drop1Mask) = dropoutApply True keepProb (V.fromList rands1) relu1Out

    (conv2Out, conv2Cache) = conv2dForward nwConv2 drop1Out
    relu2Out = applyRelu conv2Out
    (poolOut, poolCache) = maxPool2dForward 2 2 2 2 relu2Out
    n2 = t3Size poolOut
    (rands2, rands'') = splitAt n2 rands'
    (drop2Out, drop2Mask) = dropoutApply True keepProb (V.fromList rands2) poolOut

    flatShape = (t3H drop2Out, t3W drop2Out, t3C drop2Out)
    flat = flattenForward drop2Out

    (dense1Out, dense1Cache) = denseForward nwDense1 flat
    relu3Out = t1Map relu dense1Out
    n3 = t1N relu3Out
    (rands3, _) = splitAt n3 rands''
    (drop3Out, drop3Mask) = dropoutApply1 True keepProb (V.fromList rands3) relu3Out

    (dense2Out, dense2Cache) = denseForward nwDense2 drop3Out

    cache = NetworkCache
      { nc1ConvInput   = input
      , nc1ConvOut     = conv1Out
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
      , ncDense1Out    = dense1Out
      , ncDense1Cache  = dense1Cache
      , nc3DropMask    = drop3Mask
      , ncDense2Input  = drop3Out
      , ncDense2Cache  = dense2Cache
      }
  in (dense2Out, cache)

-- ============================================================
-- 推論用順伝播（Dropout なし）
-- ============================================================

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

networkBackward :: NetworkCache -> Tensor1 -> NetworkGrads
networkBackward NetworkCache{..} dLoss =
  let
    (dDense2In, grads2) = denseBackward ncDense2Cache dLoss
    dDrop3 = dDense2In { t1Data = V.zipWith (*) nc3DropMask (t1Data dDense2In) }
    dRelu3 = dDrop3
      { t1Data = V.zipWith (\x g -> g * reluGrad x) (t1Data ncDense1Out) (t1Data dDrop3) }
    (dDense1In, grads1) = denseBackward ncDense1Cache dRelu3
    (fH, fW, fC) = ncFlattenShape
    dFlat = flattenBackward fH fW fC dDense1In
    dDrop2 = dropoutBackward nc2DropMask dFlat
    dPool = maxPool2dBackward ncPoolCache dDrop2
    dRelu2 = dPool
      { t3Data = V.zipWith (\x g -> g * reluGrad x) (t3Data nc2ConvOut) (t3Data dPool) }
    (dConv2In, gradsConv2) = conv2dBackward nc2ConvCache dRelu2
    dDrop1 = dropoutBackward nc1DropMask dConv2In
    dRelu1 = dDrop1
      { t3Data = V.zipWith (\x g -> g * reluGrad x) (t3Data nc1ConvOut) (t3Data dDrop1) }
    (_, gradsConv1) = conv2dBackward nc1ConvCache dRelu1
  in NetworkGrads gradsConv1 gradsConv2 grads1 grads2

-- ============================================================
-- 重みの操作
-- ============================================================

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

scaleGrads :: Double -> NetworkGrads -> NetworkGrads
scaleGrads s ng = NetworkGrads
  { ngConv1  = ConvGrads  (vs (cgKernel (ngConv1  ng))) (vs (cgBias   (ngConv1  ng)))
  , ngConv2  = ConvGrads  (vs (cgKernel (ngConv2  ng))) (vs (cgBias   (ngConv2  ng)))
  , ngDense1 = DenseGrads (vs (dgW (ngDense1 ng)))      (vs (dgB (ngDense1 ng)))
  , ngDense2 = DenseGrads (vs (dgW (ngDense2 ng)))      (vs (dgB (ngDense2 ng)))
  }
  where vs = V.map (* s)

copyWeights :: NetworkWeights -> NetworkWeights
copyWeights = id
