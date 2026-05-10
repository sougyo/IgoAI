-- | 学習状態の保存・読み込み。
--   Binary シリアライズで全重み・Adam 状態・エージェントメタデータを保存する。
{-# LANGUAGE RecordWildCards #-}
module Checkpoint
  ( saveCheckpoint
  , loadCheckpoint
  , CheckpointData(..)
  ) where

import Control.Exception      (SomeException, try)
import Data.Binary
import Data.Binary.Put
import Data.Binary.Get
import qualified Data.ByteString.Lazy as BL
import qualified Data.Vector.Unboxed  as V
import System.IO
import Neural.Network
import Neural.Layer (ConvWeights(..), DenseWeights(..))
import Neural.Optimizer

-- ============================================================
-- Binary インスタンス（Vector.Unboxed が標準では Binary を持たないため手動定義）
-- ============================================================

putVector :: V.Vector Double -> Put
putVector v = do
  putWord64le (fromIntegral (V.length v))
  V.mapM_ putDoublele v

getVector :: Get (V.Vector Double)
getVector = do
  n  <- getWord64le
  xs <- sequence (replicate (fromIntegral n) getDoublele)
  return (V.fromList xs)

-- ============================================================
-- チェックポイントのデータ型
-- ============================================================

data CheckpointData = CheckpointData
  { ckBoardSize     :: !Int
  , ckOnlineWeights :: !NetworkWeights
  , ckTargetWeights :: !NetworkWeights
  , ckAdamState     :: !AdamState
  , ckEpsilon       :: !Double
  , ckSteps         :: !Int
  , ckEpisodes      :: !Int
  } deriving (Show)

-- ============================================================
-- 各型のシリアライズ
-- ============================================================

putConvWeights :: ConvWeights -> Put
putConvWeights cw = do
  putWord32le (fromIntegral (cwKH cw))
  putWord32le (fromIntegral (cwKW cw))
  putWord32le (fromIntegral (cwCi cw))
  putWord32le (fromIntegral (cwCo cw))
  putVector (cwKernel cw)
  putVector (cwBias cw)

getConvWeights :: Get ConvWeights
getConvWeights = do
  kH <- fromIntegral <$> getWord32le
  kW <- fromIntegral <$> getWord32le
  ci <- fromIntegral <$> getWord32le
  co <- fromIntegral <$> getWord32le
  kernel <- getVector
  bias   <- getVector
  return (ConvWeights kH kW ci co kernel bias)

putDenseWeights :: DenseWeights -> Put
putDenseWeights dw = do
  putWord32le (fromIntegral (dwNi dw))
  putWord32le (fromIntegral (dwNo dw))
  putVector (dwW dw)
  putVector (dwB dw)

getDenseWeights :: Get DenseWeights
getDenseWeights = do
  ni <- fromIntegral <$> getWord32le
  no <- fromIntegral <$> getWord32le
  w  <- getVector
  b  <- getVector
  return (DenseWeights ni no w b)

putNetworkWeights :: NetworkWeights -> Put
putNetworkWeights nw = do
  putConvWeights  (nwConv1  nw)
  putConvWeights  (nwConv2  nw)
  putDenseWeights (nwDense1 nw)
  putDenseWeights (nwDense2 nw)

getNetworkWeights :: Get NetworkWeights
getNetworkWeights = NetworkWeights
  <$> getConvWeights
  <*> getConvWeights
  <*> getDenseWeights
  <*> getDenseWeights

putVecAdam :: VecAdam -> Put
putVecAdam va = do
  putVector (vam va)
  putVector (vav va)

getVecAdam :: Get VecAdam
getVecAdam = VecAdam <$> getVector <*> getVector

putAdamState :: AdamState -> Put
putAdamState as = do
  putWord32le (fromIntegral (asStep as))
  putVecAdam (asConv1K as)
  putVecAdam (asConv1B as)
  putVecAdam (asConv2K as)
  putVecAdam (asConv2B as)
  putVecAdam (asDense1W as)
  putVecAdam (asDense1B as)
  putVecAdam (asDense2W as)
  putVecAdam (asDense2B as)

getAdamState :: Get AdamState
getAdamState = AdamState
  <$> (fromIntegral <$> getWord32le)
  <*> getVecAdam <*> getVecAdam
  <*> getVecAdam <*> getVecAdam
  <*> getVecAdam <*> getVecAdam
  <*> getVecAdam <*> getVecAdam

putCheckpoint :: CheckpointData -> Put
putCheckpoint ck = do
  putWord32le (fromIntegral (ckBoardSize     ck))
  putNetworkWeights (ckOnlineWeights ck)
  putNetworkWeights (ckTargetWeights ck)
  putAdamState      (ckAdamState     ck)
  putDoublele       (ckEpsilon       ck)
  putWord32le (fromIntegral (ckSteps    ck))
  putWord32le (fromIntegral (ckEpisodes ck))

getCheckpoint :: Get CheckpointData
getCheckpoint = CheckpointData
  <$> (fromIntegral <$> getWord32le)
  <*> getNetworkWeights
  <*> getNetworkWeights
  <*> getAdamState
  <*> getDoublele
  <*> (fromIntegral <$> getWord32le)
  <*> (fromIntegral <$> getWord32le)

-- ============================================================
-- 公開 API
-- ============================================================

saveCheckpoint :: FilePath -> CheckpointData -> IO ()
saveCheckpoint path ck = do
  let bs = runPut (putCheckpoint ck)
  BL.writeFile path bs
  hPutStrLn stderr $ "[Checkpoint] Saved to: " ++ path

loadCheckpoint :: FilePath -> IO (Either String CheckpointData)
loadCheckpoint path = do
  result <- try (BL.readFile path) :: IO (Either SomeException BL.ByteString)
  case result of
    Left ex -> return (Left (show ex))
    Right bs -> case runGetOrFail getCheckpoint bs of
      Left  (_, _, err) -> return (Left err)
      Right (_, _, ck)  -> return (Right ck)
