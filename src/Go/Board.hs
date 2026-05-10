-- | 盤面の表現と基本操作。
--   盤面はフラットな Unboxed Vector で管理し、インデックスは row*boardSize+col。
module Go.Board
  ( Board
  , emptyBoard
  , getStone
  , setStone
  , validPos
  , neighbors
  , getGroup
  , getLiberties
  , removeGroup
  , boardToDoubles
  ) where

import qualified Data.Vector.Unboxed as V
import qualified Data.Set            as Set
import Go.Types

-- | 盤面型：長さ boardSize^2 の Int ベクトル
type Board = V.Vector Stone

-- | 空の盤面を生成
emptyBoard :: Board
emptyBoard = V.replicate (boardSize * boardSize) 0

-- | 座標の石を取得
getStone :: Board -> Pos -> Stone
getStone b (r, c) = b V.! (r * boardSize + c)

-- | 指定座標に石を置いた新しい盤面を返す（不変操作）
setStone :: Board -> Pos -> Stone -> Board
setStone b (r, c) s = b V.// [(r * boardSize + c, s)]

-- | 座標が盤内かどうか
validPos :: Pos -> Bool
validPos (r, c) = r >= 0 && r < boardSize && c >= 0 && c < boardSize

-- | 隣接する有効な座標を返す（上下左右）
neighbors :: Pos -> [Pos]
neighbors (r, c) = filter validPos
  [ (r-1, c), (r+1, c), (r, c-1), (r, c+1) ]

-- | BFS で連続する同色の石のグループを求める
getGroup :: Board -> Pos -> Set.Set Pos
getGroup board start = bfs Set.empty [start]
  where
    stone = getStone board start
    bfs visited []     = visited
    bfs visited (p:ps)
      | Set.member p visited = bfs visited ps
      | otherwise =
          let visited' = Set.insert p visited
              nexts    = filter
                (\n -> getStone board n == stone && not (Set.member n visited'))
                (neighbors p)
          in bfs visited' (ps ++ nexts)

-- | グループの呼吸点（隣接する空点）を求める
getLiberties :: Board -> Set.Set Pos -> Set.Set Pos
getLiberties board group = Set.fromList
  [ n
  | p <- Set.toList group
  , n <- neighbors p
  , getStone board n == 0
  ]

-- | グループを盤面から取り除く（石を空にする）
removeGroup :: Board -> Set.Set Pos -> Board
removeGroup board group =
  board V.// [ (r * boardSize + c, 0) | (r, c) <- Set.toList group ]

-- | 盤面をニューラルネットワーク入力用の Double ベクトルに変換
--   値は -1.0（白）/ 0.0（空）/ 1.0（黒）
boardToDoubles :: Board -> V.Vector Double
boardToDoubles = V.map fromIntegral
