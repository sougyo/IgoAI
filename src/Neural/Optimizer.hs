-- | Adam オプティマイザ（Adaptive Moment Estimation）。
--   参考: Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014)
--
--   更新式:
--     m_t = β1 * m_{t-1} + (1 - β1) * g_t          （一次モーメント）
--     v_t = β2 * v_{t-1} + (1 - β2) * g_t^2        （二次モーメント）
--     m̂_t = m_t / (1 - β1^t)                        （バイアス補正）
--     v̂_t = v_t / (1 - β2^t)
--     θ_t = θ_{t-1} - α * m̂_t / (√v̂_t + ε)
{-# LANGUAGE RecordWildCards #-}
module Neural.Optimizer
  ( AdamConfig(..)
  , AdamState(..)
  , VecAdam(..)
  , defaultAdamConfig
  , initAdamState
  , adamUpdate
  ) where

import qualified Data.Vector.Unboxed as V
import Neural.Network
import Neural.Layer (ConvWeights(..), DenseWeights(..), ConvGrads(..), DenseGrads(..))

-- | Adam のハイパーパラメータ
data AdamConfig = AdamConfig
  { adamLR    :: !Double  -- 学習率 α（デフォルト 0.001）
  , adamBeta1 :: !Double  -- 一次モーメント係数 β1（デフォルト 0.9）
  , adamBeta2 :: !Double  -- 二次モーメント係数 β2（デフォルト 0.999）
  , adamEps   :: !Double  -- 数値安定化用 ε（デフォルト 1e-8）
  } deriving (Show)

defaultAdamConfig :: AdamConfig
defaultAdamConfig = AdamConfig
  { adamLR    = 0.001
  , adamBeta1 = 0.9
  , adamBeta2 = 0.999
  , adamEps   = 1e-8
  }

-- | 各パラメータベクトルに対する Adam の状態
data VecAdam = VecAdam
  { vam :: !(V.Vector Double)  -- 一次モーメント m
  , vav :: !(V.Vector Double)  -- 二次モーメント v
  } deriving (Show, Eq)

-- | ネットワーク全体の Adam 状態
data AdamState = AdamState
  { asStep   :: !Int       -- タイムステップ t
  , asConv1K :: !VecAdam   -- Conv1 カーネル
  , asConv1B :: !VecAdam   -- Conv1 バイアス
  , asConv2K :: !VecAdam   -- Conv2 カーネル
  , asConv2B :: !VecAdam   -- Conv2 バイアス
  , asDense1W :: !VecAdam  -- Dense1 重み
  , asDense1B :: !VecAdam  -- Dense1 バイアス
  , asDense2W :: !VecAdam  -- Dense2 重み
  , asDense2B :: !VecAdam  -- Dense2 バイアス
  } deriving (Show, Eq)

-- | Adam 状態をゼロで初期化
initAdamState :: NetworkWeights -> AdamState
initAdamState nw = AdamState
  { asStep    = 0
  , asConv1K  = zeroVA (cwKernel (nwConv1 nw))
  , asConv1B  = zeroVA (cwBias   (nwConv1 nw))
  , asConv2K  = zeroVA (cwKernel (nwConv2 nw))
  , asConv2B  = zeroVA (cwBias   (nwConv2 nw))
  , asDense1W = zeroVA (dwW (nwDense1 nw))
  , asDense1B = zeroVA (dwB (nwDense1 nw))
  , asDense2W = zeroVA (dwW (nwDense2 nw))
  , asDense2B = zeroVA (dwB (nwDense2 nw))
  }
  where zeroVA v = VecAdam (V.replicate (V.length v) 0.0)
                            (V.replicate (V.length v) 0.0)

-- | 1ベクトルの Adam 更新ステップ
updateVec :: AdamConfig -> Int -> VecAdam -> V.Vector Double -> V.Vector Double -> (V.Vector Double, VecAdam)
updateVec AdamConfig{..} t va w g =
  let b1t   = adamBeta1 ^ t
      b2t   = adamBeta2 ^ t
      -- モーメント更新
      m'    = V.zipWith (\mi gi -> adamBeta1 * mi + (1 - adamBeta1) * gi) (vam va) g
      v'    = V.zipWith (\vi gi -> adamBeta2 * vi + (1 - adamBeta2) * gi * gi) (vav va) g
      -- バイアス補正
      mHat  = V.map (/ (1 - b1t)) m'
      vHat  = V.map (/ (1 - b2t)) v'
      -- パラメータ更新
      w'    = V.zipWith (\wi (mi, vi) -> wi - adamLR * mi / (sqrt vi + adamEps))
                        w (V.zip mHat vHat)
  in (w', VecAdam m' v')

-- | Adam による全ネットワーク重みの更新
adamUpdate :: AdamConfig
           -> AdamState
           -> NetworkWeights
           -> NetworkGrads
           -> (NetworkWeights, AdamState)
adamUpdate cfg as nw ng =
  let t = asStep as + 1

      (kc1', ac1k) = updateVec cfg t (asConv1K as) (cwKernel (nwConv1 nw)) (cgKernel (ngConv1 ng))
      (bc1', ac1b) = updateVec cfg t (asConv1B as) (cwBias   (nwConv1 nw)) (cgBias   (ngConv1 ng))
      (kc2', ac2k) = updateVec cfg t (asConv2K as) (cwKernel (nwConv2 nw)) (cgKernel (ngConv2 ng))
      (bc2', ac2b) = updateVec cfg t (asConv2B as) (cwBias   (nwConv2 nw)) (cgBias   (ngConv2 ng))
      (wd1', ad1w) = updateVec cfg t (asDense1W as) (dwW (nwDense1 nw)) (dgW (ngDense1 ng))
      (bd1', ad1b) = updateVec cfg t (asDense1B as) (dwB (nwDense1 nw)) (dgB (ngDense1 ng))
      (wd2', ad2w) = updateVec cfg t (asDense2W as) (dwW (nwDense2 nw)) (dgW (ngDense2 ng))
      (bd2', ad2b) = updateVec cfg t (asDense2B as) (dwB (nwDense2 nw)) (dgB (ngDense2 ng))

      nw' = nw
        { nwConv1  = (nwConv1  nw) { cwKernel = kc1', cwBias = bc1' }
        , nwConv2  = (nwConv2  nw) { cwKernel = kc2', cwBias = bc2' }
        , nwDense1 = (nwDense1 nw) { dwW = wd1', dwB = bd1' }
        , nwDense2 = (nwDense2 nw) { dwW = wd2', dwB = bd2' }
        }

      as' = as
        { asStep    = t
        , asConv1K  = ac1k, asConv1B  = ac1b
        , asConv2K  = ac2k, asConv2B  = ac2b
        , asDense1W = ad1w, asDense1B = ad1b
        , asDense2W = ad2w, asDense2B = ad2b
        }

  in (nw', as')
