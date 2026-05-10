-- | 活性化関数とその微分。純粋関数として実装。
module Neural.Activation
  ( relu
  , reluGrad
  , applyRelu
  , reluBackward
  ) where

import qualified Data.Vector.Unboxed as V
import Neural.Tensor

-- | ReLU: max(0, x)
{-# INLINE relu #-}
relu :: Double -> Double
relu x = if x > 0 then x else 0

-- | ReLU の微分: 1 if x > 0, else 0
{-# INLINE reluGrad #-}
reluGrad :: Double -> Double
reluGrad x = if x > 0 then 1 else 0

-- | Tensor3 に ReLU を適用
applyRelu :: Tensor3 -> Tensor3
applyRelu = t3Map relu

-- | ReLU の逆伝播。
--   forward の出力（または入力）と上流勾配を受け取り、入力の勾配を返す。
--   relu(x) の入力が正なら勾配を通し、負なら 0 にする。
reluBackward :: Tensor3  -- ^ ReLU 層への入力（forwardの入力）
             -> Tensor3  -- ^ 上流から来た勾配 dL/d_output
             -> Tensor3  -- ^ 入力への勾配 dL/d_input
reluBackward input dOut = dOut
  { t3Data = V.zipWith (\x g -> g * reluGrad x) (t3Data input) (t3Data dOut) }
