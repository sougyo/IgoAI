-- | IgoAI メインエントリポイント。
--   使い方:
--     IgoAI train [checkpoint.bin]   -- 学習開始/再開（Ctrl+C で中断・保存）
--     IgoAI play  [checkpoint.bin]   -- 学習済みモデルと対局
--     IgoAI demo  [checkpoint.bin]   -- AI 同士の自動対局デモ
module Main where

import Control.Exception     (SomeException, try)
import Data.IORef
import Data.List             (intercalate)
import System.Environment    (getArgs)
import System.IO             (hSetBuffering, BufferMode(..), stdout, stderr, hPutStrLn)
import System.Random         (StdGen, newStdGen)

import Go.Types
import Go.Board
import Go.Rules
import RL.DQN
import RL.ReplayBuffer
import Checkpoint

-- ============================================================
-- エントリポイント
-- ============================================================

main :: IO ()
main = do
  hSetBuffering stdout LineBuffering
  args <- getArgs
  case args of
    ["train"]          -> trainMode "checkpoint.bin"  Nothing
    ["train", ckPath]  -> trainMode ckPath            Nothing
    ["play"]           -> playMode  "checkpoint.bin"
    ["play",  ckPath]  -> playMode  ckPath
    ["demo"]           -> demoMode  "checkpoint.bin"
    ["demo",  ckPath]  -> demoMode  ckPath
    _                  -> printUsage

printUsage :: IO ()
printUsage = mapM_ putStrLn
  [ "IgoAI - 9路盤囲碁深層Q学習"
  , ""
  , "使い方:"
  , "  IgoAI train [checkpoint.bin]  -- 学習開始/再開"
  , "  IgoAI play  [checkpoint.bin]  -- AI と対局（人間=黒番）"
  , "  IgoAI demo  [checkpoint.bin]  -- AI 同士の対局デモ"
  , ""
  , "学習中は Ctrl+C でいつでも中断・保存できます。"
  ]

-- ============================================================
-- 訓練モード
-- ============================================================

trainMode :: FilePath -> Maybe Int -> IO ()
trainMode ckPath _mbSeed = do
  gen <- newStdGen
  let cfg = defaultConfig

  -- チェックポイントから再開、なければ新規作成
  agent0 <- loadOrInitAgent gen cfg ckPath

  agentRef <- newIORef agent0
  putStrLn "[Train] 学習開始。Ctrl+C で中断・保存します。"
  putStrLn $ "[Train] バッファ容量=" ++ show (dqnBufferCap cfg)
          ++ " ウォームアップ=" ++ show (dqnWarmup cfg)

  -- 割り込みハンドラ付きで学習ループを実行
  result <- try (trainLoop agentRef ckPath) :: IO (Either SomeException ())
  case result of
    Left ex -> do
      hPutStrLn stderr $ "\n[Train] 中断: " ++ show ex
      agent <- readIORef agentRef
      saveAgentCheckpoint ckPath agent
    Right _ -> return ()

-- | 学習ループ（エピソードごとに進捗を表示）
trainLoop :: IORef DQNAgent -> FilePath -> IO ()
trainLoop agentRef ckPath = go (0 :: Int)
  where
    go episodesSinceLastSave = do
      agent <- readIORef agentRef
      agent' <- agentEpisode agent
      writeIORef agentRef agent'

      let ep  = agEpisodes agent'
          eps = agEpsilon  agent'
          sz  = bufferSize (agBuffer agent')
          st  = agSteps    agent'

      -- 10エピソードごとに進捗を表示
      if ep `mod` 10 == 0
        then putStrLn $ "[Ep " ++ show ep ++ "] "
                     ++ "ε=" ++ showF3 eps
                     ++ " buf=" ++ show sz
                     ++ " steps=" ++ show st
        else return ()

      -- 1000エピソードごとに自動保存
      let eps2 = episodesSinceLastSave + 1
      if eps2 >= 1000
        then do
          saveAgentCheckpoint ckPath agent'
          go 0
        else go eps2

-- ============================================================
-- 対局モード（人間 vs AI）
-- ============================================================

playMode :: FilePath -> IO ()
playMode ckPath = do
  result <- loadCheckpoint ckPath
  case result of
    Left err -> do
      putStrLn $ "[Play] チェックポイントの読み込み失敗: " ++ err
      putStrLn "[Play] 新規ネットワークで開始します（未学習）。"
      gen <- newStdGen
      let agent = newAgent gen defaultConfig
      humanVsAI agent
    Right ck -> do
      gen <- newStdGen
      let agent = checkpointToAgent gen ck defaultConfig
      putStrLn $ "[Play] チェックポイントを読み込みました (episode=" ++ show (ckEpisodes ck) ++ ")"
      humanVsAI agent

humanVsAI :: DQNAgent -> IO ()
humanVsAI agent0 = do
  putStrLn "=== 囲碁対局 ==="
  putStrLn "あなた: 黒 (X)  AI: 白 (O)"
  putStrLn "入力形式: 行 列文字 (例: 5 E) または 行 列番号 (例: 5 5) または pass"
  playLoop newGame agent0
  where
    playLoop gs agent = do
      printBoard (gsBoard gs)
      putStrLn $ "手番: " ++ show (gsColor gs) ++ "  手数: " ++ show (gsMoveCount gs)
      if isGameOver gs
        then announceResult gs
        else case gsColor gs of
          Black -> do
            -- 人間の入力
            putStr "あなたの手 (行 列 または pass): "
            line <- getLine
            case parseHumanMove line gs of
              Nothing -> do
                putStrLn "非合法手です。再入力してください。"
                playLoop gs agent
              Just (gs', _) -> playLoop gs' agent
          White -> do
            -- AI の手番
            let (action, agent') = selectAction agent gs
            putStrLn $ "AI の手: " ++ showAction action
            let gs' = applyAIMove gs action
            playLoop gs' agent'

    applyAIMove gs action =
      let mv = if action == 81 then Pass else Place (action `div` 9, action `mod` 9)
      in case applyMove gs mv of
           Just gs' -> gs'
           Nothing  -> case applyMove gs Pass of
                         Just gs' -> gs'
                         Nothing  -> gs

announceResult :: GameState -> IO ()
announceResult gs = do
  let (b, w) = scoreGame gs
  putStrLn ""
  putStrLn "=== 終局 ==="
  putStrLn $ "黒の得点: " ++ show b
  putStrLn $ "白の得点: " ++ show w
  putStrLn $ "勝者: " ++ show (winner gs)

-- ============================================================
-- デモモード（AI 同士の対局）
-- ============================================================

demoMode :: FilePath -> IO ()
demoMode ckPath = do
  result <- loadCheckpoint ckPath
  gen <- newStdGen
  let mkAgent ck = checkpointToAgent gen ck defaultConfig
  agent <- case result of
    Left err -> do
      putStrLn $ "[Demo] " ++ err ++ " - 新規ネットワークを使用"
      return (newAgent gen defaultConfig)
    Right ck -> do
      putStrLn $ "[Demo] チェックポイント読み込み (ep=" ++ show (ckEpisodes ck) ++ ")"
      return (mkAgent ck)

  putStrLn "=== AI 対局デモ ==="
  demoLoop newGame agent agent (0 :: Int)
  where
    demoLoop gs blackAgent whiteAgent moveCount = do
      printBoard (gsBoard gs)
      putStrLn $ "手番: " ++ show (gsColor gs)
      if isGameOver gs
        then announceResult gs
        else do
          let (action, curAgent) = selectAction (case gsColor gs of
                                                   Black -> blackAgent
                                                   White -> whiteAgent) gs
          putStrLn $ "AI の手: " ++ showAction action
          let gs' = case applyMove gs (if action == 81 then Pass else Place (action `div` 9, action `mod` 9)) of
                      Just s  -> s
                      Nothing -> case applyMove gs Pass of
                                   Just s -> s
                                   Nothing -> gs
          case gsColor gs of
            Black -> demoLoop gs' curAgent whiteAgent (moveCount+1)
            White -> demoLoop gs' blackAgent curAgent (moveCount+1)

-- ============================================================
-- 盤面表示
-- ============================================================

printBoard :: Board -> IO ()
printBoard board = do
  putStrLn ""
  putStrLn "   A B C D E F G H I"
  mapM_ printRow [0..8]
  putStrLn ""
  where
    printRow r = do
      putStr $ (if r < 9 then " " else "") ++ show (9 - r) ++ " "
      putStrLn $ intercalate " " [ showStone (getStone board (r, c)) | c <- [0..8] ]
    showStone  1 = "X"  -- 黒
    showStone (-1) = "O"  -- 白
    showStone _  = "."  -- 空

-- ============================================================
-- 入力パース
-- ============================================================

-- | 人間の入力をパースして着手を適用
--   対応フォーマット:
--     "5 E" または "5 e"  -- 行番号(1-9) + 列文字(A-I)
--     "5 5"               -- 行番号(1-9) + 列番号(1-9)
--     "pass"              -- パス
parseHumanMove :: String -> GameState -> Maybe (GameState, Action)
parseHumanMove input gs
  | strip (map toLower' input) == "pass" = case applyMove gs Pass of
      Just gs' -> Just (gs', Pass)
      Nothing  -> Nothing
  | otherwise = case words (map toLower' input) of
      [rStr, cStr] -> do
        rNum <- safeRead rStr
        let r = 9 - rNum
            c = colIndex cStr
        if validPos (r, c)
          then case applyMove gs (Place (r, c)) of
                 Just gs' -> Just (gs', Place (r, c))
                 Nothing  -> Nothing
          else Nothing
      _ -> Nothing
  where
    toLower' c | c >= 'A' && c <= 'Z' = toEnum (fromEnum c + 32)
               | otherwise = c
    strip = reverse . dropWhile (== ' ') . reverse . dropWhile (== ' ')
    -- 列: 文字 (a-i) または数字 (1-9) のどちらも対応
    colIndex [c] | c >= 'a' && c <= 'i' = fromEnum c - fromEnum 'a'
    colIndex s   = case safeRead s of
                     Just n | n >= 1 && n <= 9 -> n - 1
                     _ -> -1
    safeRead :: String -> Maybe Int
    safeRead s = case reads s of
                   [(n, "")] -> Just n
                   _         -> Nothing

showAction :: Int -> String
showAction 81 = "pass"
showAction idx =
  let r = idx `div` 9
      c = idx `mod` 9
      cols = "ABCDEFGHI"
  in [cols !! c] ++ " " ++ show (9 - r)

-- ============================================================
-- チェックポイント管理
-- ============================================================

loadOrInitAgent :: StdGen -> DQNConfig -> FilePath -> IO DQNAgent
loadOrInitAgent gen cfg ckPath = do
  result <- try (loadCheckpoint ckPath) :: IO (Either SomeException (Either String CheckpointData))
  case result of
    Right (Right ck) -> do
      putStrLn $ "[Train] チェックポイントから再開 (episode=" ++ show (ckEpisodes ck) ++ ")"
      return (checkpointToAgent gen ck cfg)
    _ -> do
      putStrLn "[Train] 新規エージェントを初期化"
      return (newAgent gen cfg)

saveAgentCheckpoint :: FilePath -> DQNAgent -> IO ()
saveAgentCheckpoint path agent = do
  let ck = CheckpointData
             { ckOnlineWeights = agOnline  agent
             , ckTargetWeights = agTarget  agent
             , ckAdamState     = agAdam    agent
             , ckEpsilon       = agEpsilon agent
             , ckSteps         = agSteps   agent
             , ckEpisodes      = agEpisodes agent
             }
  saveCheckpoint path ck

checkpointToAgent :: StdGen -> CheckpointData -> DQNConfig -> DQNAgent
checkpointToAgent gen ck cfg =
  let base = newAgent gen cfg
  in base
       { agOnline   = ckOnlineWeights ck
       , agTarget   = ckTargetWeights ck
       , agAdam     = ckAdamState     ck
       , agEpsilon  = ckEpsilon       ck
       , agSteps    = ckSteps         ck
       , agEpisodes = ckEpisodes      ck
       }

-- ============================================================
-- ユーティリティ
-- ============================================================

showF3 :: Double -> String
showF3 x =
  let s = show (fromIntegral (round (x * 1000) :: Int) / 1000.0 :: Double)
  in take 5 s
