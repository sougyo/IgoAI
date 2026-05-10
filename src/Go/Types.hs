-- | 基本型の定義。石の値・座標・色を表す。
module Go.Types
  ( Stone
  , Pos
  , Color(..)
  , toStone
  , flipColor
  , defaultBoardSize
  ) where

-- | 盤面の交点の状態。0=空、1=黒石、-1=白石
type Stone = Int

-- | 盤上の座標 (行, 列)。0オリジン。左上が (0,0)
type Pos = (Int, Int)

-- | 石の色
data Color = Black | White
  deriving (Show, Eq, Ord)

-- | 色を石の値に変換
toStone :: Color -> Stone
toStone Black =  1
toStone White = -1

-- | 相手の色を返す
flipColor :: Color -> Color
flipColor Black = White
flipColor White = Black

-- | デフォルトの盤面サイズ（9路盤）
--   実際の盤面サイズは GameState.gsBoardSize または DQNConfig.dqnBoardSize で保持する
defaultBoardSize :: Int
defaultBoardSize = 9
