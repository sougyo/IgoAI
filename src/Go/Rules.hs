-- | 囲碁のルール実装。合法手判定・着手・取り・コウ・終局・得点計算。
--   盤サイズは GameState.gsBoardSize に保持し、各関数はそこから参照する。
module Go.Rules
  ( Action(..)
  , GameState(..)
  , newGame
  , legalMoves
  , legalMovesIdx
  , applyMove
  , isGameOver
  , scoreGame
  , winner
  , boardForCurrentPlayer
  ) where

import qualified Data.Vector.Unboxed as V
import qualified Data.Set            as Set
import Go.Types
import Go.Board

-- | 着手の種類：石を置く or パス
data Action = Place Pos | Pass
  deriving (Show, Eq, Ord)

-- | ゲームの完全な状態
data GameState = GameState
  { gsBoardSize  :: !Int         -- ^ 盤サイズ（実行時に確定）
  , gsBoard      :: !Board       -- ^ 現在の盤面
  , gsColor      :: !Color       -- ^ 次に打つ手番
  , gsKo         :: !(Maybe Pos) -- ^ コウによる着手禁止点
  , gsPrevPassed :: !Bool        -- ^ 直前の手がパスだったか
  , gsCaptured   :: !(Int, Int)  -- ^ (黒が取った石数, 白が取った石数)
  , gsMoveCount  :: !Int         -- ^ 総手数
  } deriving (Show)

-- | 新規ゲームを開始（黒番から）。盤サイズを引数で指定。
newGame :: Int -> GameState
newGame bs = GameState
  { gsBoardSize  = bs
  , gsBoard      = emptyBoard bs
  , gsColor      = Black
  , gsKo         = Nothing
  , gsPrevPassed = False
  , gsCaptured   = (0, 0)
  , gsMoveCount  = 0
  }

-- | 指定座標への着手が合法かどうかを判定
isLegalPlace :: GameState -> Pos -> Bool
isLegalPlace gs pos
  | not (validPos bs pos)       = False
  | getStone bs board pos /= 0  = False
  | Just pos == gsKo gs         = False
  | otherwise                   = not isSuicide
  where
    bs       = gsBoardSize gs
    board    = gsBoard gs
    color    = gsColor gs
    stone    = toStone color
    oppStone = toStone (flipColor color)
    board'   = setStone bs board pos stone
    myGroup  = getGroup bs board' pos
    capturesOpp = any
      (\n -> getStone bs board' n == oppStone
          && Set.null (getLiberties bs board' (getGroup bs board' n)))
      (neighbors bs pos)
    isSuicide = Set.null (getLiberties bs board' myGroup) && not capturesOpp

-- | 現局面での合法手一覧（パスを含む）
legalMoves :: GameState -> [Action]
legalMoves gs =
  let bs = gsBoardSize gs
  in Pass : [ Place (r, c)
            | r <- [0..bs-1]
            , c <- [0..bs-1]
            , isLegalPlace gs (r, c)
            ]

-- | 合法な盤上の着手インデックス一覧（パスを除く、0 .. bs^2-1）
legalMovesIdx :: GameState -> [Int]
legalMovesIdx gs =
  let bs = gsBoardSize gs
  in [ r * bs + c
     | r <- [0..bs-1]
     , c <- [0..bs-1]
     , isLegalPlace gs (r, c)
     ]

-- | 着手を適用し、新しいゲーム状態を返す。
applyMove :: GameState -> Action -> Maybe GameState
applyMove gs Pass = Just gs
  { gsColor      = flipColor (gsColor gs)
  , gsKo         = Nothing
  , gsPrevPassed = True
  , gsMoveCount  = gsMoveCount gs + 1
  }
applyMove gs (Place pos)
  | not (isLegalPlace gs pos) = Nothing
  | otherwise = Just gs
      { gsBoard      = board2
      , gsColor      = flipColor color
      , gsKo         = koPoint
      , gsPrevPassed = False
      , gsCaptured   = gsCaptured'
      , gsMoveCount  = gsMoveCount gs + 1
      }
  where
    bs       = gsBoardSize gs
    board    = gsBoard gs
    color    = gsColor gs
    stone    = toStone color
    oppStone = toStone (flipColor color)
    board1   = setStone bs board pos stone
    capturedGroups =
      [ grp
      | n <- neighbors bs pos
      , getStone bs board1 n == oppStone
      , let grp = getGroup bs board1 n
      , Set.null (getLiberties bs board1 grp)
      ]
    (board2, numCaptured) = foldr
      (\grp (b, cnt) -> (removeGroup bs b grp, cnt + Set.size grp))
      (board1, 0)
      capturedGroups
    koPoint = case capturedGroups of
      [grp] | Set.size grp == 1 ->
        let capturedPos = head (Set.toList grp)
            myGrp       = getGroup bs board2 pos
        in if Set.size myGrp == 1
              && Set.size (getLiberties bs board2 myGrp) == 1
           then Just capturedPos
           else Nothing
      _ -> Nothing
    (bCaps, wCaps) = gsCaptured gs
    gsCaptured' = case color of
      Black -> (bCaps + numCaptured, wCaps)
      White -> (bCaps, wCaps + numCaptured)

-- | 終局判定：両者連続パス、または手数上限（bs^2 * 4 手）
isGameOver :: GameState -> Bool
isGameOver gs =
  let bs = gsBoardSize gs
  in gsPrevPassed gs || gsMoveCount gs >= bs * bs * 4

-- | 地計算（コミ 6.5）。戻り値: (黒の合計点, 白の合計点)
scoreGame :: GameState -> (Double, Double)
scoreGame gs =
  let bs = gsBoardSize gs
      board = gsBoard gs
      (blackTerr, whiteTerr) = countTerritories bs board
      (bCaps, wCaps)         = gsCaptured gs
      blackScore = fromIntegral blackTerr + fromIntegral bCaps
      whiteScore = fromIntegral whiteTerr + fromIntegral wCaps + 6.5
  in (blackScore, whiteScore)

-- | 勝者を返す
winner :: GameState -> Color
winner gs = let (b, w) = scoreGame gs in if b > w then Black else White

-- | 盤面を現在の手番プレイヤー視点に正規化する
boardForCurrentPlayer :: GameState -> V.Vector Double
boardForCurrentPlayer gs =
  let sign = fromIntegral (toStone (gsColor gs))
  in V.map (* sign) (boardToDoubles (gsBoard gs))

-- ============================================================
-- 内部関数：地計算
-- ============================================================

countTerritories :: Int -> Board -> (Int, Int)
countTerritories bs board = go allPos Set.empty 0 0
  where
    allPos = [(r, c) | r <- [0..bs-1], c <- [0..bs-1]]
    go []     _       bT wT = (bT, wT)
    go (p:ps) visited bT wT
      | Set.member p visited          = go ps visited bT wT
      | getStone bs board p /= 0      = go ps (Set.insert p visited) bT wT
      | otherwise =
          let (region, borderingColors) = floodEmpty bs board p
              visited' = Set.union visited region
              stones   = Set.toList borderingColors
              (bAdd, wAdd)
                | all (== 1)  stones && not (null stones) = (Set.size region, 0)
                | all (== -1) stones && not (null stones) = (0, Set.size region)
                | otherwise                               = (0, 0)
          in go ps visited' (bT + bAdd) (wT + wAdd)

floodEmpty :: Int -> Board -> Pos -> (Set.Set Pos, Set.Set Stone)
floodEmpty bs board start = go [start] Set.empty Set.empty
  where
    go []     region colors = (region, colors)
    go (p:ps) region colors
      | Set.member p region = go ps region colors
      | getStone bs board p /= 0 =
          go ps region (Set.insert (getStone bs board p) colors)
      | otherwise =
          let region' = Set.insert p region
              nexts   = filter (not . (`Set.member` region')) (neighbors bs p)
          in go (ps ++ nexts) region' colors
