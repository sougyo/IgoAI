-- | 囲碁のルール実装。合法手判定・着手・取り・コウ・終局・得点計算。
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
  { gsBoard      :: !Board       -- ^ 現在の盤面
  , gsColor      :: !Color       -- ^ 次に打つ手番
  , gsKo         :: !(Maybe Pos) -- ^ コウによる着手禁止点
  , gsPrevPassed :: !Bool        -- ^ 直前の手がパスだったか
  , gsCaptured   :: !(Int, Int)  -- ^ (黒が取った石数, 白が取った石数)
  , gsMoveCount  :: !Int         -- ^ 総手数
  } deriving (Show)

-- | 新規ゲームを開始（黒番から）
newGame :: GameState
newGame = GameState
  { gsBoard      = emptyBoard
  , gsColor      = Black
  , gsKo         = Nothing
  , gsPrevPassed = False
  , gsCaptured   = (0, 0)
  , gsMoveCount  = 0
  }

-- | 指定座標への着手が合法かどうかを判定
isLegalPlace :: GameState -> Pos -> Bool
isLegalPlace gs pos
  | not (validPos pos)        = False  -- 盤外
  | getStone board pos /= 0  = False  -- 着点に既に石がある
  | Just pos == gsKo gs      = False  -- コウ禁
  | otherwise                = not isSuicide
  where
    board    = gsBoard gs
    color    = gsColor gs
    stone    = toStone color
    oppStone = toStone (flipColor color)
    board'   = setStone board pos stone          -- 仮置き
    myGroup  = getGroup board' pos
    -- 隣接する相手グループで呼吸点がゼロになるものが存在すれば着手によって取りが発生
    capturesOpp = any
      (\n -> getStone board' n == oppStone
          && Set.null (getLiberties board' (getGroup board' n)))
      (neighbors pos)
    -- 自分のグループの呼吸点がゼロで、かつ取りも発生しない → 自殺手
    isSuicide = Set.null (getLiberties board' myGroup) && not capturesOpp

-- | 現局面での合法手一覧（パスを含む）
legalMoves :: GameState -> [Action]
legalMoves gs =
  Pass : [ Place (r, c)
         | r <- [0..boardSize-1]
         , c <- [0..boardSize-1]
         , isLegalPlace gs (r, c)
         ]

-- | 合法な盤上の着手インデックス一覧（パスを除く、0..80）
legalMovesIdx :: GameState -> [Int]
legalMovesIdx gs =
  [ r * boardSize + c
  | r <- [0..boardSize-1]
  , c <- [0..boardSize-1]
  , isLegalPlace gs (r, c)
  ]

-- | 着手を適用し、新しいゲーム状態を返す。
--   非合法手の場合は Nothing を返す。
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
    board    = gsBoard gs
    color    = gsColor gs
    stone    = toStone color
    oppStone = toStone (flipColor color)

    -- 石を置く
    board1 = setStone board pos stone

    -- 取られる相手グループを収集
    capturedGroups =
      [ grp
      | n <- neighbors pos
      , getStone board1 n == oppStone
      , let grp = getGroup board1 n
      , Set.null (getLiberties board1 grp)
      ]

    -- グループを除去
    (board2, numCaptured) = foldr
      (\grp (b, cnt) -> (removeGroup b grp, cnt + Set.size grp))
      (board1, 0)
      capturedGroups

    -- コウ判定：ちょうど1石取り、かつ置いた石も1子で呼吸点1なら禁着点を設定
    koPoint = case capturedGroups of
      [grp] | Set.size grp == 1 ->
        let capturedPos = head (Set.toList grp)
            myGrp       = getGroup board2 pos
        in if Set.size myGrp == 1
              && Set.size (getLiberties board2 myGrp) == 1
           then Just capturedPos
           else Nothing
      _ -> Nothing

    -- 取り石数を更新
    (bCaps, wCaps) = gsCaptured gs
    gsCaptured' = case color of
      Black -> (bCaps + numCaptured, wCaps)
      White -> (bCaps, wCaps + numCaptured)

-- | 終局判定：両者連続パス、または手数上限（9*9*4=324手）
isGameOver :: GameState -> Bool
isGameOver gs =
  gsPrevPassed gs || gsMoveCount gs >= boardSize * boardSize * 4

-- | 地計算（アジ計算＋コミ6.5）。
--   戻り値: (黒の合計点, 白の合計点)
scoreGame :: GameState -> (Double, Double)
scoreGame gs =
  let board = gsBoard gs
      (blackTerr, whiteTerr) = countTerritories board
      (bCaps, wCaps)         = gsCaptured gs
      blackScore = fromIntegral blackTerr + fromIntegral bCaps
      whiteScore = fromIntegral whiteTerr + fromIntegral wCaps + 6.5
  in (blackScore, whiteScore)

-- | 勝者を返す（Black か White）
winner :: GameState -> Color
winner gs =
  let (b, w) = scoreGame gs
  in if b > w then Black else White

-- | 盤面を「現在の手番プレイヤー視点」に正規化する。
--   現在のプレイヤーの石を 1、相手を -1 として返す。
--   ニューラルネットが「自分の石」を常に 1 と見なせるようにするため。
boardForCurrentPlayer :: GameState -> V.Vector Double
boardForCurrentPlayer gs =
  let sign = fromIntegral (toStone (gsColor gs))  -- Black=1, White=-1
  in V.map (* sign) (boardToDoubles (gsBoard gs))

-- ============================================================
-- 内部関数：地計算
-- ============================================================

-- | 全空点を対象に地を計算する（BFSで空領域を探索）
countTerritories :: Board -> (Int, Int)
countTerritories board = go allPos Set.empty 0 0
  where
    allPos = [(r, c) | r <- [0..boardSize-1], c <- [0..boardSize-1]]
    go []     _       bT wT = (bT, wT)
    go (p:ps) visited bT wT
      | Set.member p visited   = go ps visited bT wT
      | getStone board p /= 0  = go ps (Set.insert p visited) bT wT
      | otherwise =
          let (region, borderingColors) = floodEmpty board p
              visited' = Set.union visited region
              stones   = Set.toList borderingColors
              (bAdd, wAdd)
                | all (== 1)  stones && not (null stones) = (Set.size region, 0)
                | all (== -1) stones && not (null stones) = (0, Set.size region)
                | otherwise                               = (0, 0)
          in go ps visited' (bT + bAdd) (wT + wAdd)

-- | 空点から BFS して空領域と隣接する石の色集合を返す
floodEmpty :: Board -> Pos -> (Set.Set Pos, Set.Set Stone)
floodEmpty board start = go [start] Set.empty Set.empty
  where
    go []     region colors = (region, colors)
    go (p:ps) region colors
      | Set.member p region = go ps region colors
      | getStone board p /= 0 =
          go ps region (Set.insert (getStone board p) colors)
      | otherwise =
          let region' = Set.insert p region
              nexts   = filter (not . (`Set.member` region')) (neighbors p)
          in go (ps ++ nexts) region' colors
