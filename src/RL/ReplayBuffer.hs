-- | 経験再生バッファ（Experience Replay Buffer）。
--   DQN の学習安定化のため、(s, a, r, s', done) の遷移データを蓄積し、
--   ランダムにサンプリングして学習に使う。
--   リングバッファ（循環バッファ）で容量上限に達したら古い遷移を上書きする。
module RL.ReplayBuffer
  ( Transition(..)
  , ReplayBuffer
  , newBuffer
  , addTransition
  , sampleBatch
  , bufferSize
  , bufferCapacity
  ) where

import qualified Data.Vector         as BV   -- Boxed Vector（遷移データ用）
import qualified Data.Vector.Unboxed as V
import System.Random (StdGen, randomR)

-- | 1ステップの遷移データ: (状態, 行動, 報酬, 次状態, エピソード終了フラグ)
data Transition = Transition
  { trState     :: !(V.Vector Double)  -- ^ 現在の盤面（81次元）
  , trAction    :: !Int                -- ^ 選択した行動（0..80）
  , trReward    :: !Double             -- ^ 即時報酬
  , trNextState :: !(V.Vector Double)  -- ^ 次の盤面（81次元）
  , trDone      :: !Bool               -- ^ エピソード終了か
  } deriving (Show)

-- | リングバッファ型の経験再生バッファ
data ReplayBuffer = ReplayBuffer
  { rbBuffer   :: !(BV.Vector (Maybe Transition))  -- バッファ本体
  , rbHead     :: !Int                             -- 次の書き込み位置
  , rbCount    :: !Int                             -- 現在の格納数
  , rbCapacity :: !Int                             -- 最大容量
  }

-- | 新しい空のバッファを作成
newBuffer :: Int -> ReplayBuffer
newBuffer cap = ReplayBuffer
  { rbBuffer   = BV.replicate cap Nothing
  , rbHead     = 0
  , rbCount    = 0
  , rbCapacity = cap
  }

-- | 遷移データを追加（容量超過時は最古のデータを上書き）
addTransition :: Transition -> ReplayBuffer -> ReplayBuffer
addTransition tr rb =
  let idx    = rbHead rb
      buf'   = rbBuffer rb BV.// [(idx, Just tr)]
      head'  = (idx + 1) `mod` rbCapacity rb
      count' = min (rbCount rb + 1) (rbCapacity rb)
  in rb { rbBuffer = buf', rbHead = head', rbCount = count' }

-- | バッファから batch_size 個をランダムサンプリング
sampleBatch :: Int -> StdGen -> ReplayBuffer -> Maybe ([Transition], StdGen)
sampleBatch batchSize gen rb
  | rbCount rb < batchSize = Nothing
  | otherwise =
      let (transitions, gen') = sampleN batchSize gen rb
      in Just (transitions, gen')

-- | バッファの現在の格納数
bufferSize :: ReplayBuffer -> Int
bufferSize = rbCount

-- | バッファの最大容量
bufferCapacity :: ReplayBuffer -> Int
bufferCapacity = rbCapacity

-- ============================================================
-- 内部関数
-- ============================================================

-- | n 個をランダムサンプリング（重複あり）
sampleN :: Int -> StdGen -> ReplayBuffer -> ([Transition], StdGen)
sampleN 0 gen _  = ([], gen)
sampleN n gen rb =
  let (idx, gen') = randomR (0, rbCount rb - 1) gen
      Just tr     = rbBuffer rb BV.! idx  -- rbCount > 0 なので Nothing は起きない
      (rest, gen'') = sampleN (n-1) gen' rb
  in (tr : rest, gen'')
