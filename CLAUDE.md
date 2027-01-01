# 給 coding agent 的規則

這個 repo 用 Heuristic Learning 維護一個 Arkanoid policy：不訓練神經網路，只改程式碼。

## 迴圈

1. 在 dev seeds 上跑 `python -m arkanoid_hl.evaluate --name <想法> --notes "<假設>"`。
2. 看失敗：逐局輸出裡的 `deaths` 是 `[關卡, 幀]`，用 `python -m tools.replay --seed S --start F` 看那一段。
3. 先說出「程式把哪兩種情況當成一樣」，再改一個地方。常數微調放最後。
4. 跑 `python -m pytest -q`，重測 dev，把修好的失敗寫成 `tests/test_policy.py` 的案例。
5. 刷新最好成績後先簡化：關掉每條規則，沒有貢獻就刪。更新 `docs/iteration_notes.md`。

## 不可違反

- `policy.py`、`physics.py`、`vision.py` 只能用 RGB 畫面，不可 import `env` 或 `levels`，也不可讀 `info`。
- `env.py` 與 `levels.py` 已凍結。一定要改時，更新 `ENV_VERSION`，舊分數不再可比。
- holdout seeds 只用來評估凍結版本，不可拿來診斷或調參。
- `results/trials.jsonl` 只追加。失敗與診斷用的幀數也要記。
