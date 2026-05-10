-- | ニューラルネットワーク各層の順伝播・逆伝播。
--   数学的な計算部分は純粋関数として実装する。
--   ST モナドで可変ベクトルを使い高速に計算する。
--
--   注意: Haskell では大文字始まりの識別子はデータコンストラクタとして扱われるため、
--   寸法を表す変数は inH, inW, inC などの小文字始まりで命名している。
{-# LANGUAGE RecordWildCards #-}
{-# OPTIONS_GHC -Wno-deprecations #-}
module Neural.Layer
  ( -- * 重みの型
    ConvWeights(..)
  , DenseWeights(..)
    -- * キャッシュ（逆伝播に必要な中間値）
  , ConvCache(..)
  , MaxPoolCache(..)
  , DenseCache(..)
    -- * 勾配の型
  , ConvGrads(..)
  , DenseGrads(..)
    -- * 重みの初期化
  , initConvWeights
  , initDenseWeights
    -- * 順伝播
  , conv2dForward
  , maxPool2dForward
  , flattenForward
  , denseForward
  , dropoutApply
  , dropoutApply1
    -- * 逆伝播
  , conv2dBackward
  , maxPool2dBackward
  , flattenBackward
  , denseBackward
  , dropoutBackward
  ) where

import Control.Monad         (forM_)
import Control.Monad.ST      (runST)
import qualified Data.Vector.Unboxed         as V
import qualified Data.Vector.Unboxed.Mutable as MV
import System.Random         (StdGen, randomRs, split)
import Neural.Tensor

-- ============================================================
-- 重みの型定義
-- ============================================================

-- | 畳み込み層の重み
--   カーネル形状: kH × kW × Ci × Co（この順でフラット化）
data ConvWeights = ConvWeights
  { cwKH     :: !Int               -- カーネル高さ
  , cwKW     :: !Int               -- カーネル幅
  , cwCi     :: !Int               -- 入力チャネル数
  , cwCo     :: !Int               -- 出力チャネル数
  , cwKernel :: !(V.Vector Double) -- 重み (kH*kW*Ci*Co)
  , cwBias   :: !(V.Vector Double) -- バイアス (Co)
  } deriving (Show, Eq)

-- | 全結合層の重み
--   重み行列形状: No × Ni（行: 出力ニューロン, 列: 入力ニューロン）
data DenseWeights = DenseWeights
  { dwNi :: !Int               -- 入力サイズ
  , dwNo :: !Int               -- 出力サイズ
  , dwW  :: !(V.Vector Double) -- 重み (No*Ni)
  , dwB  :: !(V.Vector Double) -- バイアス (No)
  } deriving (Show, Eq)

-- ============================================================
-- キャッシュの型定義（逆伝播に必要な中間値）
-- ============================================================

-- | Conv2D の順伝播キャッシュ
data ConvCache = ConvCache
  { ccInput   :: !Tensor3    -- ゼロパディング済みの入力
  , ccPadH    :: !Int        -- 垂直パディング幅
  , ccPadW    :: !Int        -- 水平パディング幅
  , ccWeights :: !ConvWeights
  }

-- | MaxPooling の順伝播キャッシュ（argmax を保持）
data MaxPoolCache = MaxPoolCache
  { mpInput  :: !Tensor3       -- 元の入力
  , mpArgmax :: !(V.Vector Int) -- 各出力要素に対応する入力の flat インデックス
  , mpPoolH  :: !Int
  , mpPoolW  :: !Int
  , mpStrH   :: !Int
  , mpStrW   :: !Int
  , mpOutH   :: !Int
  , mpOutW   :: !Int
  }

-- | Dense の順伝播キャッシュ
data DenseCache = DenseCache
  { dcInput   :: !Tensor1
  , dcWeights :: !DenseWeights
  }

-- ============================================================
-- 勾配の型定義
-- ============================================================

data ConvGrads = ConvGrads
  { cgKernel :: !(V.Vector Double)
  , cgBias   :: !(V.Vector Double)
  } deriving (Show, Eq)

data DenseGrads = DenseGrads
  { dgW :: !(V.Vector Double)
  , dgB :: !(V.Vector Double)
  } deriving (Show, Eq)

-- ============================================================
-- 重みの初期化（He 初期化: ReLU ネットワーク向け）
-- ============================================================

-- | Box-Muller 変換で標準正規分布サンプルを生成する
boxMuller :: [Double] -> [Double] -> [Double]
boxMuller (u:us) (v:vs) =
  let r = sqrt (-2.0 * log (max 1e-10 u))
      t = 2.0 * pi * v
  in r * cos t : r * sin t : boxMuller us vs
boxMuller _ _ = []

-- | He 初期化: N(0, sqrt(2/fan_in)) からサンプリング
heInit :: StdGen -> Int -> Int -> V.Vector Double
heInit gen n fanIn =
  let (g1, g2) = split gen
      us  = take n (randomRs (0.0, 1.0) g1 :: [Double])
      vs  = take n (randomRs (0.0, 1.0) g2 :: [Double])
      std = sqrt (2.0 / fromIntegral fanIn)
  in V.fromList . take n . map (* std) $ boxMuller us vs

-- | Conv2D 重みの初期化
initConvWeights :: StdGen -> Int -> Int -> Int -> Int -> ConvWeights
initConvWeights gen kh kw ci co =
  ConvWeights kh kw ci co
    (heInit gen (kh * kw * ci * co) (kh * kw * ci))
    (V.replicate co 0.0)

-- | Dense 重みの初期化
initDenseWeights :: StdGen -> Int -> Int -> DenseWeights
initDenseWeights gen ni no =
  DenseWeights ni no
    (heInit gen (no * ni) ni)
    (V.replicate no 0.0)

-- ============================================================
-- Conv2D 順伝播
-- ============================================================

-- | ゼロパディングを適用した Tensor3 を返す
padTensor3 :: Int -> Int -> Tensor3 -> Tensor3
padTensor3 padH padW t = runST $ do
  let inH = t3H t; inW = t3W t; inC = t3C t
      pH  = inH + 2*padH
      pW  = inW + 2*padW
  out <- MV.replicate (pH * pW * inC) 0.0
  forM_ [0..inH-1] $ \h ->
    forM_ [0..inW-1] $ \w ->
      forM_ [0..inC-1] $ \c -> do
        let srcIdx = h * inW * inC + w * inC + c
            dstIdx = (h+padH) * pW * inC + (w+padW) * inC + c
        MV.write out dstIdx (t3Data t V.! srcIdx)
  result <- V.freeze out
  return (Tensor3 pH pW inC result)

-- | Conv2D 順伝播（'same' パディング: 出力サイズ = 入力サイズ）
--
--   forward の数式:
--     output[h, w, co] = bias[co]
--                       + Σ_{kh,kw,ci} kernel[kh,kw,ci,co] * padded[h+kh, w+kw, ci]
conv2dForward :: ConvWeights -> Tensor3 -> (Tensor3, ConvCache)
conv2dForward cw@ConvWeights{..} input = (output, cache)
  where
    inH  = t3H input
    inW  = t3W input
    padH = cwKH `div` 2
    padW = cwKW `div` 2
    padded = padTensor3 padH padW input
    pW     = t3W padded

    output = runST $ do
      out <- MV.new (inH * inW * cwCo)
      -- バイアスで初期化
      forM_ [0..inH*inW-1] $ \hw ->
        forM_ [0..cwCo-1] $ \co ->
          MV.write out (hw * cwCo + co) (cwBias V.! co)
      -- 畳み込み計算
      forM_ [0..inH-1]   $ \h  ->
        forM_ [0..inW-1]   $ \w  ->
          forM_ [0..cwKH-1]  $ \kh ->
            forM_ [0..cwKW-1]  $ \kw ->
              forM_ [0..cwCi-1]  $ \ci -> do
                let ih    = h + kh    -- padded テンソル内の座標
                    iw    = w + kw
                    inVal = t3Data padded V.! (ih * pW * cwCi + iw * cwCi + ci)
                forM_ [0..cwCo-1] $ \co -> do
                  let kIdx = kh * cwKW * cwCi * cwCo
                           + kw * cwCi * cwCo
                           + ci * cwCo + co
                      oIdx = h * inW * cwCo + w * cwCo + co
                  MV.modify out (+ inVal * cwKernel V.! kIdx) oIdx
      result <- V.freeze out
      return (Tensor3 inH inW cwCo result)

    cache = ConvCache padded padH padW cw

-- ============================================================
-- Conv2D 逆伝播
-- ============================================================

-- | Conv2D の逆伝播
--
--   backward の数式:
--     dKernel[kh,kw,ci,co] = Σ_{h,w} dOut[h,w,co] * padded[h+kh, w+kw, ci]
--     dBias[co]            = Σ_{h,w} dOut[h,w,co]
--     dPadded[ih,iw,ci]   += Σ_{co} dOut[h,w,co] * kernel[kh,kw,ci,co]
--                             (ここで ih=h+kh, iw=w+kw)
conv2dBackward :: ConvCache
               -> Tensor3            -- ^ 上流勾配 dL/dOutput
               -> (Tensor3, ConvGrads)
conv2dBackward ConvCache{..} dOut = runST $ do
  let outH = t3H dOut
      outW = t3W dOut
      ConvWeights{..} = ccWeights
      padded = ccInput
      pW     = t3W padded
      pH     = t3H padded

  dKernel <- MV.replicate (cwKH * cwKW * cwCi * cwCo) 0.0
  dBias   <- MV.replicate cwCo 0.0
  dPadded <- MV.replicate (pH * pW * cwCi) 0.0

  forM_ [0..outH-1]  $ \h  ->
    forM_ [0..outW-1]  $ \w  ->
      forM_ [0..cwCo-1]  $ \co -> do
        let gVal = t3Data dOut V.! (h * outW * cwCo + w * cwCo + co)
        MV.modify dBias (+ gVal) co
        forM_ [0..cwKH-1] $ \kh ->
          forM_ [0..cwKW-1] $ \kw ->
            forM_ [0..cwCi-1] $ \ci -> do
              let kIdx  = kh * cwKW * cwCi * cwCo + kw * cwCi * cwCo + ci * cwCo + co
                  pIdx  = (h + kh) * pW * cwCi + (w + kw) * cwCi + ci
                  inVal = t3Data padded V.! pIdx
              MV.modify dKernel (+ gVal * inVal) kIdx
              MV.modify dPadded (+ gVal * cwKernel V.! kIdx) pIdx

  -- パディングを除去して元のサイズの入力勾配に戻す
  frozenPadded <- V.freeze dPadded
  let hOrig = pH - 2*ccPadH
      wOrig = pW - 2*ccPadW
  dInput <- MV.new (hOrig * wOrig * cwCi)
  forM_ [0..hOrig-1] $ \h ->
    forM_ [0..wOrig-1] $ \w ->
      forM_ [0..cwCi-1] $ \ci -> do
        let srcIdx = (h + ccPadH) * pW * cwCi + (w + ccPadW) * cwCi + ci
            dstIdx = h * wOrig * cwCi + w * cwCi + ci
        MV.write dInput dstIdx (frozenPadded V.! srcIdx)

  frozenKernel <- V.freeze dKernel
  frozenBias   <- V.freeze dBias
  frozenInput  <- V.freeze dInput
  return
    ( Tensor3 hOrig wOrig cwCi frozenInput
    , ConvGrads frozenKernel frozenBias
    )

-- ============================================================
-- MaxPool2D 順伝播・逆伝播
-- ============================================================

-- | MaxPool2D 順伝播
--   出力サイズ = floor((input - pool) / stride) + 1
maxPool2dForward :: Int -> Int -> Int -> Int -> Tensor3 -> (Tensor3, MaxPoolCache)
maxPool2dForward poolH poolW strH strW input = (output, cache)
  where
    inH  = t3H input; inW = t3W input; inC = t3C input
    outH = (inH - poolH) `div` strH + 1
    outW = (inW - poolW) `div` strW + 1

    (outputData, argmaxData) = runST $ do
      out    <- MV.replicate (outH * outW * inC) 0.0
      argmax <- MV.replicate (outH * outW * inC) 0

      forM_ [0..outH-1] $ \h' ->
        forM_ [0..outW-1] $ \w' ->
          forM_ [0..inC-1] $ \c -> do
            let oIdx   = h' * outW * inC + w' * inC + c
                startH = h' * strH
                startW = w' * strW
                -- プール窓内の全インデックスとその値のペア
                idxs   = [ ih * inW * inC + iw * inC + c
                         | ih <- [startH..min (startH+poolH-1) (inH-1)]
                         , iw <- [startW..min (startW+poolW-1) (inW-1)] ]
                pairs  = map (\i -> (t3Data input V.! i, i)) idxs
                -- 最大値と対応するインデックスを選択
                (maxVal, maxIdx) = foldr1
                  (\a@(va,_) b@(vb,_) -> if va >= vb then a else b)
                  pairs
            MV.write out    oIdx maxVal
            MV.write argmax oIdx maxIdx

      o <- V.freeze out
      a <- V.freeze argmax
      return (o, a)

    output = Tensor3 outH outW inC outputData
    cache  = MaxPoolCache input argmaxData poolH poolW strH strW outH outW

-- | MaxPool2D 逆伝播
--   argmax の位置にのみ勾配を流す（max でなかった位置は 0）
maxPool2dBackward :: MaxPoolCache -> Tensor3 -> Tensor3
maxPool2dBackward MaxPoolCache{..} dOut = runST $ do
  let inH = t3H mpInput; inW = t3W mpInput; inC = t3C mpInput
  dInput <- MV.replicate (inH * inW * inC) 0.0
  forM_ [0..mpOutH-1] $ \h' ->
    forM_ [0..mpOutW-1] $ \w' ->
      forM_ [0..inC-1] $ \c -> do
        let oIdx  = h' * mpOutW * inC + w' * inC + c
            inIdx = mpArgmax V.! oIdx
            gVal  = t3Data dOut V.! oIdx
        MV.modify dInput (+ gVal) inIdx
  result <- V.freeze dInput
  return (Tensor3 inH inW inC result)

-- ============================================================
-- Flatten / Unflatten
-- ============================================================

-- | Tensor3 を Tensor1 にフラット化する（データのコピーなし）
flattenForward :: Tensor3 -> Tensor1
flattenForward t = Tensor1 (t3H t * t3W t * t3C t) (t3Data t)

-- | Tensor1 を Tensor3 に戻す（逆伝播用）
flattenBackward :: Int -> Int -> Int -> Tensor1 -> Tensor3
flattenBackward h w c t1 = Tensor3 h w c (t1Data t1)

-- ============================================================
-- Dense（全結合）順伝播・逆伝播
-- ============================================================

-- | Dense 順伝播
--   output[o] = bias[o] + Σ_i W[o,i] * input[i]
denseForward :: DenseWeights -> Tensor1 -> (Tensor1, DenseCache)
denseForward dw@DenseWeights{..} input = (output, cache)
  where
    output = runST $ do
      out <- MV.new dwNo
      forM_ [0..dwNo-1] $ \o -> do
        -- バイアスを初期値として、各入力との積和を計算
        let row = V.slice (o * dwNi) dwNi dwW
            val = dwB V.! o + V.sum (V.zipWith (*) row (t1Data input))
        MV.write out o val
      result <- V.freeze out
      return (Tensor1 dwNo result)
    cache = DenseCache input dw

-- | Dense 逆伝播
--   dW[o,i] = dOut[o] * input[i]
--   dBias[o] = dOut[o]
--   dIn[i]  = Σ_o W[o,i] * dOut[o]
denseBackward :: DenseCache
              -> Tensor1          -- ^ 上流勾配 dL/dOutput
              -> (Tensor1, DenseGrads)
denseBackward DenseCache{..} dOut = runST $ do
  let DenseWeights{..} = dcWeights
  dW  <- MV.replicate (dwNo * dwNi) 0.0
  dB  <- MV.replicate dwNo 0.0
  dIn <- MV.replicate dwNi 0.0
  forM_ [0..dwNo-1] $ \o -> do
    let g = t1Data dOut V.! o
    MV.write dB o g
    forM_ [0..dwNi-1] $ \i -> do
      MV.modify dW  (+ g * t1Data dcInput V.! i) (o * dwNi + i)
      MV.modify dIn (+ g * dwW V.! (o * dwNi + i)) i
  fw  <- V.freeze dW
  fb  <- V.freeze dB
  fi  <- V.freeze dIn
  return (Tensor1 dwNi fi, DenseGrads fw fb)

-- ============================================================
-- Dropout（逆ドロップアウト: 訓練時にスケール、推論時はそのまま）
-- ============================================================

-- | Tensor3 へのドロップアウト適用（訓練モード用）
--   keepProb の確率でニューロンを保持し、1/keepProb でスケーリング。
dropoutApply :: Bool             -- ^ 訓練モードか（False なら恒等変換）
             -> Double           -- ^ 保持確率 keepProb
             -> V.Vector Double  -- ^ [0,1) の一様乱数（呼び出し元が生成）
             -> Tensor3
             -> (Tensor3, V.Vector Double)  -- ^ (出力, マスク)
dropoutApply training keepProb uniforms input
  | not training = (input, V.replicate (t3Size input) 1.0)
  | otherwise =
      let mask    = V.imap (\i _ ->
                      if uniforms V.! i < keepProb then 1.0 / keepProb else 0.0)
                    (t3Data input)
          outData = V.zipWith (*) mask (t3Data input)
      in (input { t3Data = outData }, mask)

-- | Tensor1 へのドロップアウト適用
dropoutApply1 :: Bool -> Double -> V.Vector Double -> Tensor1 -> (Tensor1, V.Vector Double)
dropoutApply1 training keepProb uniforms input
  | not training = (input, V.replicate (t1N input) 1.0)
  | otherwise =
      let mask    = V.imap (\i _ ->
                      if uniforms V.! i < keepProb then 1.0 / keepProb else 0.0)
                    (t1Data input)
          outData = V.zipWith (*) mask (t1Data input)
      in (input { t1Data = outData }, mask)

-- | Dropout 逆伝播：順伝播と同じマスクを乗じるだけ
dropoutBackward :: V.Vector Double  -- ^ 順伝播で生成したマスク
                -> Tensor3          -- ^ 上流勾配
                -> Tensor3
dropoutBackward mask dOut =
  dOut { t3Data = V.zipWith (*) mask (t3Data dOut) }
