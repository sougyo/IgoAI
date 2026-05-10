-- | ニューラルネットワーク用テンソル型。
--   Tensor3: 3次元（高さ×幅×チャネル、HWC レイアウト）
--   Tensor1: 1次元（全結合層の入出力）
module Neural.Tensor
  ( Tensor3(..)
  , Tensor1(..)
  , t3At
  , t1At
  , t3Zero
  , t1Zero
  , t3FromVector
  , t1FromVector
  , t3Add
  , t1Add
  , t3Map
  , t1Map
  , t1Dot
  , t1Scale
  , t3Size
  , t1Size
  ) where

import qualified Data.Vector.Unboxed as V

-- | 3次元テンソル（HWC レイアウト）
--   インデックス: h * W * C + w * C + c
data Tensor3 = Tensor3
  { t3H    :: !Int              -- ^ 高さ
  , t3W    :: !Int              -- ^ 幅
  , t3C    :: !Int              -- ^ チャネル数
  , t3Data :: !(V.Vector Double)
  } deriving (Show, Eq)

-- | 1次元テンソル
data Tensor1 = Tensor1
  { t1N    :: !Int
  , t1Data :: !(V.Vector Double)
  } deriving (Show, Eq)

-- | 3次元テンソルの要素アクセス
{-# INLINE t3At #-}
t3At :: Tensor3 -> Int -> Int -> Int -> Double
t3At t h w c = t3Data t V.! (h * t3W t * t3C t + w * t3C t + c)

-- | 1次元テンソルの要素アクセス
{-# INLINE t1At #-}
t1At :: Tensor1 -> Int -> Double
t1At t i = t1Data t V.! i

-- | ゼロ埋め 3次元テンソル
t3Zero :: Int -> Int -> Int -> Tensor3
t3Zero h w c = Tensor3 h w c (V.replicate (h * w * c) 0.0)

-- | ゼロ埋め 1次元テンソル
t1Zero :: Int -> Tensor1
t1Zero n = Tensor1 n (V.replicate n 0.0)

-- | Vector から Tensor3 を作成
t3FromVector :: Int -> Int -> Int -> V.Vector Double -> Tensor3
t3FromVector = Tensor3

-- | Vector から Tensor1 を作成
t1FromVector :: V.Vector Double -> Tensor1
t1FromVector v = Tensor1 (V.length v) v

-- | 要素ごとの加算（Tensor3）
t3Add :: Tensor3 -> Tensor3 -> Tensor3
t3Add a b = a { t3Data = V.zipWith (+) (t3Data a) (t3Data b) }

-- | 要素ごとの加算（Tensor1）
t1Add :: Tensor1 -> Tensor1 -> Tensor1
t1Add a b = a { t1Data = V.zipWith (+) (t1Data a) (t1Data b) }

-- | 全要素に関数を適用（Tensor3）
t3Map :: (Double -> Double) -> Tensor3 -> Tensor3
t3Map f t = t { t3Data = V.map f (t3Data t) }

-- | 全要素に関数を適用（Tensor1）
t1Map :: (Double -> Double) -> Tensor1 -> Tensor1
t1Map f t = t { t1Data = V.map f (t1Data t) }

-- | 内積
t1Dot :: Tensor1 -> Tensor1 -> Double
t1Dot a b = V.sum (V.zipWith (*) (t1Data a) (t1Data b))

-- | スカラー倍
t1Scale :: Double -> Tensor1 -> Tensor1
t1Scale s t = t { t1Data = V.map (* s) (t1Data t) }

-- | テンソルの総要素数
t3Size :: Tensor3 -> Int
t3Size t = t3H t * t3W t * t3C t

t1Size :: Tensor1 -> Int
t1Size = t1N
