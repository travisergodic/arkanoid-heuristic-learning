# Arkanoid Heuristic Learning

把翁家翌（Jiayi Weng）的 [Heuristic Learning](https://trinkle23897.github.io/learning-beyond-gradients/#zh) 用在 Arkanoid 打磚塊：不訓練神經網路、不用梯度，由 coding agent 看失敗、改程式碼、留下紀錄與測試。

Policy 只看 RGB 畫面，每幀選一個動作：

```python
action = policy(obs, step)
```

| 版本 | Holdout 全破率 | 平均過關（共 8） | 平均幀數 | 每局掉命 | 平均分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chase` 追著球跑 | 40% | 5.84 | 47,306 | 2.72 | 52,451 |
| `intercept` 直線預測落點 | 78% | 7.48 | 85,507 | 0.14 | 69,597 |
| `aim` 模型預測＋選擊球角度 | 92% | 7.82 | 29,055 | 0.98 | 59,816 |
| `guard` ＋留在來得及救球的位置 | 100% | 8.00 | 30,339 | 0.32 | 60,819 |
| **`final` ＋撿膠囊與雷射** | **100%** | **8.00** | **24,282** | 0.26 | 71,894 |

Holdout 是 50 個開發時沒用過的 seeds，程式凍結後每個版本跑一次。每局 3 命，上限 108,000 幀，共 8 關。錄影：[`results/final_seed3_6x.mp4`](results/final_seed3_6x.mp4)（6 倍速）。

![累積環境幀數與成績](results/sample_efficiency.png)

圖中每點是一次 dev 評估，最左邊幾次為了省時間只跑到 30,000 幀；下跌的點是消融。

## 第二個環境：別人寫的遊戲

自己寫環境又自己寫 policy，容易不知不覺互相配合，所以再接一個不是我們寫的：[wkeeling/arkanoid](https://github.com/wkeeling/arkanoid)（pygame，800x600，5 關）。遊戲程式沒有修改，同一份 `policy.py` 跑兩邊，只換偵測器、追球方式與一組尺寸（`World`）。

| 版本（完整局，上限 108,000 幀） | Seeds | 全破率 | 平均過關（共 5） | 平均幀數 | 每局掉命 |
| --- | --- | ---: | ---: | ---: | ---: |
| `chase` | dev 20 | 0% | 0.85 | 108,000 | 0.00 |
| `intercept` | dev 20 | 0% | 0.90 | 108,000 | 0.00 |
| `final`，關掉瞄準 | dev 20 | 0% | 2.00 | 108,000 | 0.45 |
| `final` | dev 20 | 100% | 5.00 | 34,137 | 0.45 |
| **`final`** | **holdout 50** | **98%** | **4.96** | 38,281 | 0.52 |

- **直接搬過去不行。** 只換偵測器與尺寸時，20,000 幀內平均只過 0.5 關，還輸給 `chase` 的 1.1 關。修好反彈角、追球半徑與開火方式三個差異後，同樣 20,000 幀過 2.9 關。過程見[迭代筆記](docs/iteration_notes.md)。
- **瞄準在這裡是必要的。** 第 3 關是金磚迷宮，關掉瞄準的 20 局全部卡在那裡。
- **分數在這裡會誤導。** `chase` 一局都沒全破，平均分卻是 101,820，比 `final` 的 74,875 還高：卡在關裡越久，打掉的敵人越多。
- **失敗的那局是時間到**：還有 7 命，但在第 3 關迷宮耗了 82,000 幀。這一關仍是弱點。
- 開發時沒有讀遊戲的 `ball.py` 與關卡檔，球的行為是從畫面量的。但讀 `game.py` 主迴圈時看到了球速常數，所以不算完全黑盒。
- 遊戲圖片多半來自原版街機，所以不放進這個 repo，由 `tools.setup_wkeeling` 下載固定的 commit。

![第二個環境的累積幀數與成績](results/sample_efficiency_wkeeling.png)

最左邊六個點只跑 20,000 幀，下跌的點是消融與基準。

## 看數字前要知道的事

- **這不是原版 Arkanoid。** Atari 2600／ALE 沒有這款遊戲，NES 版需要有版權的 ROM。第一個環境是自行撰寫的 Arkanoid 式遊戲：金磚、銀磚、七種膠囊、多球、雷射、敵人、球速遞增與 8 個原創關卡。分數不能和原版或 Breakout 比。
- **第一個環境和 policy 出自同一個 agent。** 執行時 policy 只拿得到像素，但物理常數（六個反彈角、球速級距）是開發者已知的，不是從黑盒探測出來的。這比翁家翌的 Atari 設定容易。
- **第一個環境不算難。** 只會接球的 `intercept` 給足時間也有 78% 全破。瞄準的主要價值是效率：`final` 用不到三成的幀數打完，而且 50 局都沒有失敗。
- **分數不是主要指標。** 慢慢打會多拿敵人與膠囊分數，所以先看全破率，再看幀數。B 膠囊會直接過關並加 10,000 分；不主動撿膠囊的 `guard` 可作對照。

## 使用

```sh
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 -m arkanoid_hl.evaluate --name try1 --notes "假設"      # dev：20 個 seeds
python3 -m arkanoid_hl.evaluate --stage 3 --name stage3         # 單獨測一關
python3 -m tools.replay --seed 3 --out runs/seed3.mp4           # 錄影，需要 ffmpeg
python3 -m tools.plot                                           # 重畫曲線

python3 -m tools.setup_wkeeling                                 # 下載第二個遊戲
python3 -m arkanoid_hl.evaluate --game wkeeling --name try2     # replay 也接受 --game
```

`--version` 可選 `chase`、`intercept`、`track`、`aim`、`guard`、`loot`、`final`；`--set '{"laser": false}'` 可關掉單一機制。每次評估都會寫進 ledger。

## Policy 怎麼打

1. **看**（`vision.py`）：從顏色找出球、擋板、磚牆、膠囊、敵人。被遮住的磚沿用上一幀的記憶。
2. **追蹤**（`physics.py`）：用反彈後的直線擬合速度，再對齊到可能的速度值，消除像素取整誤差。第二個遊戲的球速連續變化，改用最近一幀的位移。
3. **預測**：在重建的磚牆裡模擬球的飛行，得到落點、時間和會打掉的磚。
4. **瞄準**：擋板六段對應六個角度。每個都模擬一次，選能最快打掉最多磚、又來得及到位的。
5. **守位**：還有時間就待在球下方，防敵人把球彈開。時間夠才去撿膠囊；有雷射就打上方的磚。

## 對照翁家翌的設計

| 原設計 | 這裡 |
| --- | --- |
| LBG 的閉環：探測 → 偵測器 → policy → 紀錄 → 看失敗 → 修改 → 簡化 | [`CLAUDE.md`](CLAUDE.md) 寫成固定流程 |
| `trials.jsonl`、`summary.csv`、累計樣本數 | `results/`，另記程式碼雜湊與逐局結果 |
| `hl_benchmark` 的 dev／holdout 分離、只追加、保留舊版 policy | `evaluate.py` 的 `SPLITS` 與 `VERSIONS`；holdout 拒絕參數覆寫 |
| 後續版的 `policy(obs, step)`：只看公開觀測 | 相同介面，由測試檢查 policy 沒有 import 環境 |
| 失敗寫成回歸測試；刷新成績後刪規則 | `tests/`；`retry` 與兩拍前瞻經消融後刪除 |

程式碼是重新撰寫的，沒有複製原 repo。逐步過程與消融見 [`docs/iteration_notes.md`](docs/iteration_notes.md)。

## 參考

- [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients)
- [Beating Neural Nets with Code](https://github.com/Trinkle23897/beating-neural-nets)
- [EnvPool 1.4.0 的 Breakout policy](https://github.com/sail-sg/envpool/blob/v1.4.0/envpool/atari/_paddle.py)
