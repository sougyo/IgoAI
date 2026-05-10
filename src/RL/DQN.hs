-- | 深層Q学習（Deep Q-Network）エージェント。
--
--   アルゴリズム概要:
--   1. ε-グリーディ戦略で行動を選択
--   2. 遷移を経験再生バッファに格納
--   3. バッファからミニバッチをサンプリングし、TD 誤差で学習
--      y_i = r_i + γ * max_a' Q̂(s'_i, a')  (終局でなければ)
--      y_i = r_i                              (終局なら)
--      損失 = MSE(y_i, Q(s_i, a_i))
--   4. C ステップごとにターゲットネットワークをオンラインネットワークにコピー
{-# LANGUAGE RecordWildCards #-}
{-# OPTIONS_GHC -Wno-deprecations #-}
module RL.DQN
  ( DQNConfig(..)
  , DQNAgent(..)
  , defaultConfig
  , newAgent
  , selectAction
  , storeTransition
  , trainStep
  , updateTargetNetwork
  , agentEpisode
  ) where

import qualified Data.Vector.Unboxed as V
import System.Random (StdGen, randomR, randomRs, split)
import Neural.Tensor
import Neural.Network
import Neural.Layer (ConvWeights(..), DenseWeights(..), ConvGrads(..), DenseGrads(..))
import Neural.Optimizer
import RL.ReplayBuffer
import Go.Types
import Go.Rules

-- ============================================================
-- 設定
-- ============================================================

data DQNConfig = DQNConfig
  { dqnBoardSize    :: !Int     -- 盤サイズ
  , dqnGamma        :: !Double  -- 割引率 γ
  , dqnEpsilonInit  :: !Double  -- 探索率の初期値
  , dqnEpsilonMin   :: !Double  -- 探索率の最小値
  , dqnEpsilonDecay :: !Double  -- 探索率の減衰率（ステップごとに乗算）
  , dqnBatchSize    :: !Int     -- ミニバッチサイズ
  , dqnBufferCap    :: !Int     -- リプレイバッファ容量
  , dqnTargetUpdate :: !Int     -- ターゲットネット更新間隔（ステップ数）
  , dqnKeepProb     :: !Double  -- Dropout の保持確率
  , dqnWarmup       :: !Int     -- 学習開始に必要な最小遷移数
  , dqnTrainFreq    :: !Int     -- 学習を行うステップ間隔（1=毎ステップ、4=4ステップに1回）
  , dqnAdamCfg      :: !AdamConfig
  } deriving (Show)

defaultConfig :: DQNConfig
defaultConfig = DQNConfig
  { dqnBoardSize    = defaultBoardSize
  , dqnGamma        = 0.99
  , dqnEpsilonInit  = 1.0
  , dqnEpsilonMin   = 0.05
  , dqnEpsilonDecay = 0.999
  , dqnBatchSize    = 16
  , dqnBufferCap    = 5000
  , dqnTargetUpdate = 100
  , dqnKeepProb     = 0.8
  , dqnWarmup       = 200
  , dqnTrainFreq    = 4
  , dqnAdamCfg      = defaultAdamConfig
  }

-- ============================================================
-- エージェント状態
-- ============================================================

data DQNAgent = DQNAgent
  { agOnline   :: !NetworkWeights
  , agTarget   :: !NetworkWeights
  , agAdam     :: !AdamState
  , agBuffer   :: !ReplayBuffer
  , agEpsilon  :: !Double
  , agSteps    :: !Int
  , agEpisodes :: !Int
  , agConfig   :: !DQNConfig
  , agRng      :: !StdGen
  }

-- | 新しい DQN エージェントを初期化
newAgent :: StdGen -> DQNConfig -> DQNAgent
newAgent gen cfg =
  let (g1, g4) = split gen
      online   = initNetwork g1 (dqnBoardSize cfg)
      target   = copyWeights online
      adam     = initAdamState online
      buf      = newBuffer (dqnBufferCap cfg)
  in DQNAgent
       { agOnline   = online
       , agTarget   = target
       , agAdam     = adam
       , agBuffer   = buf
       , agEpsilon  = dqnEpsilonInit cfg
       , agSteps    = 0
       , agEpisodes = 0
       , agConfig   = cfg
       , agRng      = g4
       }

-- ============================================================
-- 行動選択（ε-グリーディ）
-- ============================================================

-- | 盤面状態をネットワーク入力用の bs×bs×1 Tensor3 に変換
boardToTensor :: Int -> V.Vector Double -> Tensor3
boardToTensor bs v = Tensor3 bs bs 1 v

-- | 合法手のみを考慮してQ値の argmax を選択
greedyAction :: V.Vector Double -> [Int] -> Int
greedyAction qvals legalIdxs =
  let pairs = map (\i -> (qvals V.! i, i)) legalIdxs
  in snd (maximum pairs)

-- | ε-グリーディ行動選択。合法手のみから選ぶ。
--   合法手がない場合はパスを表す特別値 bs^2 を返す。
selectAction :: DQNAgent -> GameState -> (Int, DQNAgent)
selectAction agent gs =
  let legal    = legalMovesIdx gs
      bs       = dqnBoardSize (agConfig agent)
      (u, rng') = randomR (0.0, 1.0) (agRng agent)
      agent0   = agent { agRng = rng' }
  in if null legal
     then (bs * bs, agent0)
     else if u < agEpsilon agent
          then let (idx, rng'') = randomR (0, length legal - 1) (agRng agent0)
                   agent1 = agent0 { agRng = rng'' }
               in (legal !! idx, agent1)
          else let stateVec = boardForCurrentPlayer gs
                   t3       = boardToTensor bs stateVec
                   qvals    = t1Data (networkForwardInfer (agOnline agent) t3)
               in (greedyAction qvals legal, agent0)

-- ============================================================
-- 遷移の格納
-- ============================================================

-- | 遷移データをバッファに格納し、ε を減衰させる
storeTransition :: Transition -> DQNAgent -> DQNAgent
storeTransition tr agent =
  let buf'  = addTransition tr (agBuffer agent)
      eps'  = max (dqnEpsilonMin cfg) (agEpsilon agent * dqnEpsilonDecay cfg)
      cfg   = agConfig agent
  in agent { agBuffer = buf', agEpsilon = eps', agSteps = agSteps agent + 1 }

-- ============================================================
-- 学習ステップ
-- ============================================================

-- | ミニバッチをサンプリングして1回の重み更新を行う。
trainStep :: DQNAgent -> DQNAgent
trainStep agent =
  let cfg = agConfig agent
      mbResult = sampleBatch (dqnBatchSize cfg) (agRng agent) (agBuffer agent)
  in case mbResult of
       Nothing -> agent
       Just (batch, rng') ->
         let agent0    = agent { agRng = rng' }
             bs        = dqnBoardSize cfg
             nd        = networkDims bs
             randCount = bs*bs*48 + ndOutPoolH nd * ndOutPoolH nd * 48 + ndDense1Size nd
             (g1, rng'') = split rng'
             rands     = take (randCount * dqnBatchSize cfg) (randomRs (0.0, 1.0) g1 :: [Double])
             totalGrads = computeBatchGrads agent0 batch rands
             avgGrads   = scaleGrads (1.0 / fromIntegral (dqnBatchSize cfg)) totalGrads
             (online', adam') = adamUpdate (dqnAdamCfg cfg) (agAdam agent0) (agOnline agent0) avgGrads
         in agent0 { agOnline = online', agAdam = adam', agRng = rng'' }

-- | バッチ全体の勾配の総和を計算
computeBatchGrads :: DQNAgent -> [Transition] -> [Double] -> NetworkGrads
computeBatchGrads agent batch rands = foldl addGrads zeroGrads perSampleGrads
  where
    nw  = agOnline agent
    cfg = agConfig agent
    bs  = dqnBoardSize cfg
    nd  = networkDims bs

    zeroGrads = NetworkGrads
      { ngConv1  = ConvGrads  (V.replicate (V.length (cwKernel (nwConv1  nw))) 0.0)
                              (V.replicate (V.length (cwBias   (nwConv1  nw))) 0.0)
      , ngConv2  = ConvGrads  (V.replicate (V.length (cwKernel (nwConv2  nw))) 0.0)
                              (V.replicate (V.length (cwBias   (nwConv2  nw))) 0.0)
      , ngDense1 = DenseGrads (V.replicate (V.length (dwW (nwDense1 nw)))      0.0)
                              (V.replicate (V.length (dwB (nwDense1 nw)))      0.0)
      , ngDense2 = DenseGrads (V.replicate (V.length (dwW (nwDense2 nw)))      0.0)
                              (V.replicate (V.length (dwB (nwDense2 nw)))      0.0)
      }

    randCount = bs*bs*48 + ndOutPoolH nd * ndOutPoolH nd * 48 + ndDense1Size nd
    perSampleGrads = zipWith (sampleGrad agent) (chunks randCount rands) batch

-- | 1サンプルの勾配を計算
sampleGrad :: DQNAgent -> [Double] -> Transition -> NetworkGrads
sampleGrad agent rands tr =
  let cfg   = agConfig agent
      bs    = dqnBoardSize cfg
      nw    = agOnline agent
      tgt   = agTarget agent
      keep  = dqnKeepProb cfg
      gamma = dqnGamma cfg

      s   = boardToTensor bs (trState tr)
      (qOut, cache) = networkForward nw rands keep s

      targetVal =
        if trDone tr
        then trReward tr
        else let s'    = boardToTensor bs (trNextState tr)
                 qNext = t1Data (networkForwardInfer tgt s')
             in trReward tr + gamma * V.maximum qNext

      predQ   = t1Data qOut V.! trAction tr
      errGrad = -2.0 * (targetVal - predQ)

      dOut = Tensor1 (bs*bs) $ V.generate (bs*bs)
               (\i -> if i == trAction tr then errGrad else 0.0)

  in networkBackward cache dOut

-- ============================================================
-- ターゲットネットワークの更新
-- ============================================================

updateTargetNetwork :: DQNAgent -> DQNAgent
updateTargetNetwork agent = agent { agTarget = copyWeights (agOnline agent) }

-- ============================================================
-- エピソードのシミュレーション
-- ============================================================

-- | 1エピソードを実行し、エージェントを更新して返す。
--   エージェントは常に黒番で、白番はランダムプレイヤー。
agentEpisode :: DQNAgent -> IO DQNAgent
agentEpisode agent0 = do
  let bs    = dqnBoardSize (agConfig agent0)
      (rng1, rng2) = split (agRng agent0)
      agent = agent0 { agRng = rng1, agEpisodes = agEpisodes agent0 + 1 }
  go agent (newGame bs) rng2
  where
    go :: DQNAgent -> GameState -> StdGen -> IO DQNAgent
    go agent gs rng
      | isGameOver gs = return agent
      | gsColor gs == Black = do
          let bs = dqnBoardSize (agConfig agent)
          let (action, agent1) = selectAction agent gs
          let move = if action == bs*bs
                     then Pass
                     else Place (action `div` bs, action `mod` bs)
          let gs' = case applyMove gs move of
                      Just s  -> s
                      Nothing -> gs
          let done = isGameOver gs'
          (gs'', rng') <- if done || gsColor gs' == Black
                          then return (gs', rng)
                          else randomMove gs' rng
          let done2  = isGameOver gs''
              reward = if done2
                       then if winner gs'' == Black then 1.0 else -1.0
                       else 0.0
              tr = Transition
                     { trState     = boardForCurrentPlayer gs
                     , trAction    = action
                     , trReward    = reward
                     , trNextState = boardForCurrentPlayer gs''
                     , trDone      = done2
                     }
              agent2  = storeTransition tr agent1
              cfg     = agConfig agent2
              doTrain = bufferSize (agBuffer agent2) >= dqnWarmup cfg
                     && agSteps agent2 `mod` dqnTrainFreq cfg == 0
              agent3  = if doTrain then trainStep agent2 else agent2
              agent4  = if agSteps agent3 `mod` dqnTargetUpdate cfg == 0
                        then updateTargetNetwork agent3
                        else agent3
          if done2
            then return agent4
            else go agent4 gs'' rng'
      | otherwise = do
          (gs', rng') <- randomMove gs rng
          go agent gs' rng'

-- | ランダムな合法手を選んで打つ
randomMove :: GameState -> StdGen -> IO (GameState, StdGen)
randomMove gs rng =
  let legal = legalMoves gs
      (idx, rng') = randomR (0, length legal - 1) rng
      action = legal !! idx
  in case applyMove gs action of
       Just gs' -> return (gs', rng')
       Nothing  -> return (gs { gsColor = flipColor (gsColor gs) }, rng')

-- ============================================================
-- ユーティリティ
-- ============================================================

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = take n xs : chunks n (drop n xs)
