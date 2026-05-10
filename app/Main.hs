-- | IgoAI メインエントリポイント。
--   使い方:
--     IgoAI train [--size N] [checkpoint.bin]   -- 学習開始/再開（Ctrl+C で中断・保存）
--     IgoAI play  [--size N] [checkpoint.bin]   -- 学習済みモデルと対局
--     IgoAI demo  [--size N] [checkpoint.bin]   -- AI 同士の自動対局デモ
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
  let (sizeM, rest) = parseSize args
      bs = case sizeM of { Just n -> n; Nothing -> defaultBoardSize }
  case rest of
    ["train"]          -> trainMode bs "checkpoint.bin" Nothing
    ["train", ckPath]  -> trainMode bs ckPath           Nothing
    ["play"]           -> playMode  bs "checkpoint.bin"
    ["play",  ckPath]  -> playMode  bs ckPath
    ["demo"]           -> demoMode  bs "checkpoint.bin"
    ["demo",  ckPath]  -> demoMode  bs ckPath
    _                  -> printUsage

-- | コマンドライン引数のどこにあっても --size N を取り出す
parseSize :: [String] -> (Maybe Int, [String])
parseSize [] = (Nothing, [])
parseSize ("--size" : n : rest) = case reads n of
  [(x, "")] -> (Just x, rest)
  _         -> let (m, r) = parseSize (n : rest) in (m, "--size" : r)
parseSize (x : rest) = let (m, r) = parseSize rest in (m, x : r)

printUsage :: IO ()
printUsage = mapM_ putStrLn
  [ "IgoAI - 囲碁深層Q学習"
  , ""
  , "使い方:"
  , "  IgoAI train [--size N] [checkpoint.bin]  -- 学習開始/再開"
  , "  IgoAI play  [--size N] [checkpoint.bin]  -- AI と対局（人間=黒番）"
  , "  IgoAI demo  [--size N] [checkpoint.bin]  -- AI 同士の対局デモ"
  , ""
  , "  --size N : 盤サイズ（デフォルト: 9）。例: --size 5"
  , "  チェックポイントが存在する場合は保存済みの盤サイズを優先します。"
  , ""
  , "学習中は Ctrl+C でいつでも中断・保存できます。"
  ]

-- ============================================================
-- 訓練モード
-- ============================================================

trainMode :: Int -> FilePath -> Maybe Int -> IO ()
trainMode bsDefault ckPath _mbSeed = do
  gen <- newStdGen
  agent0 <- loadOrInitAgent gen bsDefault ckPath
  let cfg = agConfig agent0
  agentRef <- newIORef agent0
  putStrLn "[Train] 学習開始。Ctrl+C で中断・保存します。"
  putStrLn $ "[Train] 盤サイズ=" ++ show (dqnBoardSize cfg)
          ++ " バッファ容量=" ++ show (dqnBufferCap cfg)
          ++ " ウォームアップ=" ++ show (dqnWarmup cfg)

  result <- try (trainLoop agentRef ckPath) :: IO (Either SomeException ())
  case result of
    Left ex -> do
      hPutStrLn stderr $ "\n[Train] 中断: " ++ show ex
      agent <- readIORef agentRef
      saveAgentCheckpoint ckPath agent
    Right _ -> return ()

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

      if ep `mod` 10 == 0
        then putStrLn $ "[Ep " ++ show ep ++ "] "
                     ++ "ε=" ++ showF3 eps
                     ++ " buf=" ++ show sz
                     ++ " steps=" ++ show st
        else return ()

      let eps2 = episodesSinceLastSave + 1
      if eps2 >= 1000
        then do
          saveAgentCheckpoint ckPath agent'
          go 0
        else go eps2

-- ============================================================
-- 対局モード（人間 vs AI）
-- ============================================================

playMode :: Int -> FilePath -> IO ()
playMode bsDefault ckPath = do
  result <- loadCheckpoint ckPath
  gen <- newStdGen
  case result of
    Left err -> do
      putStrLn $ "[Play] チェックポイントの読み込み失敗: " ++ err
      putStrLn "[Play] 新規ネットワークで開始します（未学習）。"
      let cfg   = defaultConfig { dqnBoardSize = bsDefault }
          agent = newAgent gen cfg
      humanVsAI agent
    Right ck -> do
      let bs    = ckBoardSize ck
          cfg   = defaultConfig { dqnBoardSize = bs }
          agent = checkpointToAgent gen ck cfg
      putStrLn $ "[Play] チェックポイントを読み込みました (episode=" ++ show (ckEpisodes ck)
              ++ ", size=" ++ show bs ++ ")"
      humanVsAI agent

humanVsAI :: DQNAgent -> IO ()
humanVsAI agent0 = do
  let bs = dqnBoardSize (agConfig agent0)
  putStrLn "=== 囲碁対局 ==="
  putStrLn "あなた: 黒 (X)  AI: 白 (O)"
  putStrLn "入力形式: 行 列文字 (例: 5 E) または 行 列番号 (例: 5 5) または pass"
  playLoop (newGame bs) agent0
  where
    playLoop gs agent = do
      let bs = gsBoardSize gs
      printBoard bs (gsBoard gs)
      putStrLn $ "手番: " ++ show (gsColor gs) ++ "  手数: " ++ show (gsMoveCount gs)
      if isGameOver gs
        then announceResult gs
        else case gsColor gs of
          Black -> do
            putStr "あなたの手 (行 列 または pass): "
            line <- getLine
            case parseHumanMove line gs of
              Nothing -> do
                putStrLn "非合法手です。再入力してください。"
                playLoop gs agent
              Just (gs', _) -> playLoop gs' agent
          White -> do
            let (action, agent') = selectAction agent gs
            putStrLn $ "AI の手: " ++ showAction bs action
            let gs' = applyAIMove bs gs action
            playLoop gs' agent'

applyAIMove :: Int -> GameState -> Int -> GameState
applyAIMove bs gs action =
  let mv = if action == bs*bs then Pass else Place (action `div` bs, action `mod` bs)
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

demoMode :: Int -> FilePath -> IO ()
demoMode bsDefault ckPath = do
  result <- loadCheckpoint ckPath
  gen <- newStdGen
  agent <- case result of
    Left err -> do
      putStrLn $ "[Demo] " ++ err ++ " - 新規ネットワークを使用"
      let cfg = defaultConfig { dqnBoardSize = bsDefault }
      return (newAgent gen cfg)
    Right ck -> do
      let bs  = ckBoardSize ck
          cfg = defaultConfig { dqnBoardSize = bs }
      putStrLn $ "[Demo] チェックポイント読み込み (ep=" ++ show (ckEpisodes ck)
              ++ ", size=" ++ show bs ++ ")"
      return (checkpointToAgent gen ck cfg)

  putStrLn "=== AI 対局デモ ==="
  let bs = dqnBoardSize (agConfig agent)
  demoLoop (newGame bs) agent agent (0 :: Int)
  where
    demoLoop gs blackAgent whiteAgent moveCount = do
      let bs = gsBoardSize gs
      printBoard bs (gsBoard gs)
      putStrLn $ "手番: " ++ show (gsColor gs)
      if isGameOver gs
        then announceResult gs
        else do
          let curAgent = case gsColor gs of { Black -> blackAgent; White -> whiteAgent }
          let (action, curAgent') = selectAction curAgent gs
          putStrLn $ "AI の手: " ++ showAction bs action
          let gs' = applyAIMove bs gs action
          case gsColor gs of
            Black -> demoLoop gs' curAgent' whiteAgent (moveCount+1)
            White -> demoLoop gs' blackAgent curAgent' (moveCount+1)

-- ============================================================
-- 盤面表示
-- ============================================================

printBoard :: Int -> Board -> IO ()
printBoard bs board = do
  putStrLn ""
  let colNames = take bs ['A'..]
  putStrLn $ "   " ++ intercalate " " (map (:[]) colNames)
  mapM_ printRow [0..bs-1]
  putStrLn ""
  where
    printRow r = do
      let rowNum = bs - r
      putStr $ (if rowNum < 10 then " " else "") ++ show rowNum ++ " "
      putStrLn $ intercalate " " [ showStone (getStone bs board (r, c)) | c <- [0..bs-1] ]
    showStone  1    = "X"
    showStone (-1)  = "O"
    showStone _     = "."

-- ============================================================
-- 入力パース
-- ============================================================

-- | 人間の入力をパースして着手を適用
--   対応フォーマット:
--     "5 E" または "5 e"  -- 行番号(1-bs) + 列文字(A-...)
--     "5 5"               -- 行番号(1-bs) + 列番号(1-bs)
--     "pass"              -- パス
parseHumanMove :: String -> GameState -> Maybe (GameState, Action)
parseHumanMove input gs
  | strip (map toLower' input) == "pass" = case applyMove gs Pass of
      Just gs' -> Just (gs', Pass)
      Nothing  -> Nothing
  | otherwise = case words (map toLower' input) of
      [rStr, cStr] -> do
        rNum <- safeRead rStr
        let bs = gsBoardSize gs
            r  = bs - rNum
            c  = colIndex bs cStr
        if validPos bs (r, c)
          then case applyMove gs (Place (r, c)) of
                 Just gs' -> Just (gs', Place (r, c))
                 Nothing  -> Nothing
          else Nothing
      _ -> Nothing
  where
    toLower' ch | ch >= 'A' && ch <= 'Z' = toEnum (fromEnum ch + 32)
                | otherwise = ch
    strip = reverse . dropWhile (== ' ') . reverse . dropWhile (== ' ')
    colIndex bs [ch] | ch >= 'a' && fromEnum ch - fromEnum 'a' < bs =
                         fromEnum ch - fromEnum 'a'
    colIndex bs s   = case safeRead s of
                        Just n | n >= 1 && n <= bs -> n - 1
                        _ -> -1
    safeRead :: String -> Maybe Int
    safeRead s = case reads s of
                   [(n, "")] -> Just n
                   _         -> Nothing

showAction :: Int -> Int -> String
showAction bs idx
  | idx == bs*bs = "pass"
  | otherwise    =
      let r    = idx `div` bs
          c    = idx `mod` bs
          cols = ['A'..]
      in [cols !! c] ++ " " ++ show (bs - r)

-- ============================================================
-- チェックポイント管理
-- ============================================================

loadOrInitAgent :: StdGen -> Int -> FilePath -> IO DQNAgent
loadOrInitAgent gen bsDefault ckPath = do
  result <- try (loadCheckpoint ckPath) :: IO (Either SomeException (Either String CheckpointData))
  case result of
    Right (Right ck) -> do
      let bs  = ckBoardSize ck
          cfg = defaultConfig { dqnBoardSize = bs }
      putStrLn $ "[Train] チェックポイントから再開 (episode=" ++ show (ckEpisodes ck)
              ++ ", size=" ++ show bs ++ ")"
      return (checkpointToAgent gen ck cfg)
    _ -> do
      let cfg = defaultConfig { dqnBoardSize = bsDefault }
      putStrLn $ "[Train] 新規エージェントを初期化 (size=" ++ show bsDefault ++ ")"
      return (newAgent gen cfg)

saveAgentCheckpoint :: FilePath -> DQNAgent -> IO ()
saveAgentCheckpoint path agent = do
  let ck = CheckpointData
             { ckBoardSize     = dqnBoardSize (agConfig agent)
             , ckOnlineWeights = agOnline   agent
             , ckTargetWeights = agTarget   agent
             , ckAdamState     = agAdam     agent
             , ckEpsilon       = agEpsilon  agent
             , ckSteps         = agSteps    agent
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
