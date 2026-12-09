# 1142927-FinalTerm 九路圍棋

以純 HTML、CSS 與 JavaScript（ES Modules）製作的 9×9 圍棋網頁遊戲。可以雙人對戰，也可以和電腦下棋，採用中國規則數子法計分，並有完整的動畫和程式合成的音樂與音效。不需要建置工具、不使用 CDN，下載後離線也能玩；唯一的外部函式庫是「變態」難度用來執行 KataGo 神經網路的 onnxruntime-web，檔案直接放在 `vendor/`。

**▶ 線上遊玩：<https://xosaladyuox.github.io/final/>**
（GitHub Pages 網址格式為 `https://<帳號>.github.io/1142927-FinalTerm-Go/`）

測試頁：[規則測試](https://xosaladyuox.github.io/final/tests/rules.test.html)・[「困難」驗證](https://xosaladyuox.github.io/final/tests/ai-benchmark.html)・[神經網路推論驗證](https://xosaladyuox.github.io/final/tests/nn-test.html)・[「變態」對「困難」](https://xosaladyuox.github.io/final/tests/nn-benchmark.html)

## 截圖

截圖檔放在 [`docs/`](docs/) 資料夾。

| 對局中 | 終局點目 |
| :---: | :---: |
| ![對局畫面](docs/screenshot-game.jpg) | ![點死子與地盤](docs/screenshot-scoring.jpg) |
| **主選單** | **終局結果** |
| ![主選單](docs/screenshot-menu.jpg) | ![終局結果](docs/screenshot-result.jpg) |
| **圖解規則** | **手機版** |
| ![規則說明](docs/screenshot-rules.jpg) | <img src="docs/screenshot-mobile.jpg" alt="手機版" width="260"> |

## 規則摘要

| 項目 | 說明 |
| --- | --- |
| 棋盤 | 9×9，黑先，雙方輪流在交叉點落子 |
| 氣與提子 | 棋串上下左右相鄰的空點是「氣」；落子後讓對方棋串沒有氣，就把它提走 |
| 禁止自殺 | 落子後自己沒有氣、又提不到對方的子，這手不能下（能提子的話就可以下） |
| 劫 | 採用**全局同形禁止**（positional superko）：任何讓整個盤面回到之前出現過的局面的著手都不能下，所以劫不能立即提回，要先在別處下一手 |
| 停一手／認輸 | 隨時可以停一手或認輸；**雙方連續停一手**時對局結束 |
| 點死子 | 終局後點擊棋串切換死活（可按「自動判斷死子」由電腦先標記），確認後計分；有異議可選「繼續對局」 |
| 計分 | **中國規則數子法**：活子數＋地。只被單一顏色包圍的空點才算地，同時接觸黑白兩色的空點不屬於任何一方 |
| 貼目 | 白方加 7 目（可在設定中以 0.5 為單位調整，範圍 0～15） |
| 悔棋 | 不限次數；對電腦時會連同電腦的應手一起撤回 |

遊戲內「規則說明」有附圖解。

## 操作方式

| 操作 | 功能 |
| --- | --- |
| 滑鼠左鍵 | 落子（滑鼠移到交叉點會預覽；不能下的點顯示紅色 ×） |
| 觸控 | 點一下預覽，再點同一點確認落子（可在設定關閉二次確認） |
| <kbd>P</kbd> | 停一手 |
| <kbd>U</kbd>／<kbd>Ctrl</kbd>+<kbd>Z</kbd> | 悔棋 |
| <kbd>M</kbd> | 全部靜音／取消靜音 |
| <kbd>N</kbd> | 新局 |
| <kbd>Esc</kbd>／滑鼠右鍵 | 開啟選單（對話框開著時按 Esc 會關閉它） |

## 功能

### 必要功能

- **完整規則引擎**：用 BFS 計算棋串與氣、提子並統計提子數、禁止自殺、以 Zobrist 雜湊實作全局同形禁止、停一手、認輸、無限悔棋
- **終局計分**：點死子模式，中國規則數子法，貼目可調
- **非法手提示**：落點閃紅、播放錯誤音效，並說明原因（已有棋子、禁止自殺、劫、全局同形）
- **雙人對戰**：同一台裝置輪流下
- **自動存檔**：棋局（棋譜、死子標記、用時）與所有設定存在 localStorage，重新整理後可從主選單「繼續對局」
- **視覺**：深色背景與柔和光暈、立體的榧木棋盤（程式產生木紋、棋盤厚度與陰影）、5 個星位、A–J（略過 I）與 1–9 座標、漸層黑子、帶蛤碁紋理的白子、毛玻璃側邊面板
- **響應式版面**：1366×768 以上的桌機為左右版面，手機直向時面板移到棋盤下方；支援滑鼠與觸控
- **主選單、設定、圖解規則說明、對局計時**

### 加分功能

**動畫**（全部以 requestAnimationFrame 和自寫的補間工具製作）

- 落子：ease-out-back 回彈加上漣漪擴散
- 提子：被提的子每隔 60ms 依序縮小、淡出、上浮，接著化成粒子飛向提子方的計數器，計數器跳動一下
- 游標預覽半透明棋子，不能下的點顯示紅色 ×
- 最後一手的脈動光圈；只剩一氣的棋子閃爍警示（可關閉）
- 輪到誰時，指示器平滑移動，背景光暈也跟著變換色調
- 終局：地盤方塊由中心向外依序浮現、分數滾動、彩帶，最後浮現勝負文字
- 開局：棋盤和格線逐條畫出的進場動畫
- 動畫播放時鎖定輸入；遵守系統的「減少動態效果」（prefers-reduced-motion），也可以在設定中關閉動畫

**電腦對手**

- **簡單**：隨機選擇合法手，但不會填自己的眼
- **普通**：先用評分規則挑出候選手（能提子先提子 → 救被叫吃的子 → 叫吃對方 → 擴張與連接，避免自填眼和自己送吃），再以輕量 Monte Carlo 隨機對局（UCB1 分配模擬次數，每手約 0.45 秒）推演勝率決定下一手
- **困難**：**MCTS（UCT + RAVE）＋ Web Worker**，每手數萬次模擬
  - 運算全部放在 Web Worker（`ai-worker.js`），主執行緒只負責畫面，電腦思考時動畫照常流暢
  - 專用快速棋盤（`fastboard.js`）：11×11 的 `Uint8Array`（外圍一圈當邊界）、以環狀鏈結串列增量維護棋串，並記錄「虛擬氣」的個數、和與平方和，O(1) 判斷叫吃；Zobrist 雜湊判斷劫
  - 節點選擇以 UCT 和 RAVE（AMAF）混合，β 採 Gelly–Silver 公式；下一手延用對應的子樹（樹重用）
  - 展開節點時加入先驗知識：提子、救被叫吃的子、叫吃對方與 3×3 棋形（hane、cut 等）加分，第一線、自填眼與自緊氣扣分
  - 模擬依序：提掉剛被叫吃的對方棋子 → 逃出自己被叫吃的棋子（逃不掉就放棄）→ 回應對方上一手附近的 3×3 棋形（Mogo 式）→ 隨機合法手（不填真眼、避免自緊氣）
  - 開局直接下天元或星位；每手思考時間預設 3 秒，可在設定調整 1～10 秒
  - 勝率低於 5% 且已下過 20 手時主動認輸；對手停一手而電腦依目前盤面已經贏了，或所有候選手都不比停一手好時，電腦也停一手
  - 用模擬統計每點最後的歸屬，超過 70% 歸對方的棋子自動標為死子
  - 思考時顯示進度條與即時勝率（「AI 勝率 78%」），並在棋盤上淡淡標出前 3 個候選點與地盤預測（設定中的「AI 視角」可關閉）；對局結束後顯示平均模擬次數、平均思考時間，以及電腦勝率曲線和你的敗著
- **變態**：**KataGo 神經網路＋PUCT 搜尋＋Web Worker**，全部在瀏覽器本機推論，不需要後端伺服器，GitHub Pages 就能執行
  - 模型：KataGo 官方的 9 路專用網路 `kata9x9-b18c384nbt`（18 個 nested bottleneck 殘差區塊、384 通道），轉成 ONNX 並量化後為 29.8 MB（`models/`，來源與授權見[致謝](#致謝與授權)）
  - 推論：onnxruntime-web 在 Web Worker（`nn-worker.js`）中執行，主畫面不會卡頓。優先使用 WebGPU；不支援、只有軟體模擬的 GPU 或速度太慢時改用 WASM（多執行緒＋SIMD）。WASM 多執行緒需要 cross-origin isolation，GitHub Pages 不能設定標頭，所以用 coi-serviceworker 補上 COOP／COEP；仍然不行時改用單執行緒
  - 第一次選「變態」時顯示模型下載進度條（MB），模型存進 Cache API，之後開啟直接從快取讀取
  - 輸入特徵（`nn-features.js`、`kata-board.js`）照 KataGo 的 `nninputs.cpp`（fillRowV7）與 python 的 `board.py` 逐行移植：22 個平面特徵（棋子、氣數、劫與全局同形禁止點、最近 5 手、征子、Benson 活棋範圍）加上 19 個全域特徵（停一手紀錄、貼目、規則、貼目奇偶）。規則設定為中國規則數子法、貼目 7、禁止自殺、全局同形禁止
  - 搜尋（`puct.js`）：AlphaZero 式 PUCT，policy 當先驗，value 加上一小項領先目數當評估，不跑隨機模擬；沒走過的子節點用 FPU，cpuct 隨訪問數緩慢增加（同 KataGo）。以 virtual loss 一次送出 8 個（WASM）或 16 個（WebGPU）盤面批次推論；根節點用 8 種對稱的平均，其他節點隨機用一種對稱；下一手延用對應的子樹
  - 每手 visits 上限 WebGPU 800、WASM 400，另有時間上限（預設 4 秒，設定中可調 1～10 秒），第一名已不可能被追上時提早結束。裝置太慢時 visits 會自動變少，最少也會用根節點 8 種對稱平均的 policy 決定，不會退回 MCTS 版
  - 停一手：對手停一手，而且依 ownership 判定死子後數子已經贏了，就跟著停一手；policy 最高的點是停一手時也停一手。但依 ownership 數子沒有贏時一律不停（改下最好的非停一手），避免停一手就直接輸棋。搜尋樹裡雙方連續停一手的終局節點，也用同樣的方式數子，和實際終局的計分完全一致
  - 認輸：勝率連續 3 手低於 3% 時主動認輸
  - 點死子：終局直接用 ownership 判定，整串棋的平均歸屬絕對值大於 0.6 且屬於對方的才標為死子，不需要手動點
  - 思考時顯示 AI 勝率、目前領先目數與 visits 進度；可開關的「AI 視角」以漸層色顯示 ownership 地盤預測，並標出前 3 個候選點與各自的機率；對局結束後顯示勝率曲線，並標出你的敗著（讓 AI 勝率跳升最多的幾手）
  - 模型載入失敗或瀏覽器不支援時顯示提示，自動改用「困難」繼續
  - 記憶體：手機、平板（以及記憶體 4 GB 以下或曾經當掉過的裝置）用省記憶體模式，建立推論引擎時瀏覽器的記憶體高峰約 450 MB；桌機用 WASM 時先把量化權重展開成 float32，高峰約 590 MB、推論較快。早先的做法高峰約 850 MB，在 iPhone 上實際遇過載入時分頁當掉、自動重新整理，多半就是記憶體不足。如果載入途中分頁還是當掉，下次開啟會發現：WebGPU 當掉過就改用 WASM；WASM 也當掉過，就把這局交給「困難」並說明原因，不會一直重新整理。想再試，在選單重新選「變態」開新局即可
- 電腦思考時顯示「思考中…」，至少等待 0.4～0.8 秒才落子，看起來比較自然；簡單和普通的計算會分段讓出主執行緒，動畫不會卡頓
- 可選擇執黑或執白；終局時電腦會自動標記死子

**「困難」的實測數據**（`tests/ai-benchmark.html`，在容器內的 Chromium 量測）

| 項目 | 結果 |
| --- | --- |
| 每秒 playout 數 | 純隨機對局 22,592 次／秒；MCTS 搜尋（含樹的走訪）21,509 次／秒 |
| 每手平均思考時間 | 3.00 秒（平均每手 104,039 次模擬） |
| 對「普通」自動對戰 | 20 局（黑白交換）20 勝 0 敗 |
| 戰術題 | 8 / 8 題答對（能提子要提、被叫吃要逃或做活、不自填眼、能叫吃要叫吃，各 2 題） |

**「變態」的驗證與實測數據**

| 項目 | 結果 |
| --- | --- |
| 特徵編碼（`tests/nn-test.html`） | 22 個參考盤面的平面特徵、全域特徵與合法手和 Python 完全相同；另外以 2,341 個隨機盤面做模糊比對，也全部相同 |
| 推論輸出與 Python＋onnxruntime 參考值 | WASM 最大誤差 1.2e-4、WebGPU 最大誤差 2.6e-4（policy、勝率、領先目數、ownership，標準為 < 1e-3） |
| Python 參考值與 KataGo 引擎本身（`kata-raw-nn`）| 未量化模型：policy 2e-6、勝率 1e-6、領先目數 5e-4、ownership 6e-6 |
| 「變態」對「困難」自動對戰（`tests/nn-benchmark.html`） | 10 局（黑白交換，變態每手上限 4 秒、困難每手 3 秒）**10 勝 0 敗**：7 局「困難」中盤認輸；3 局「困難」停一手後，「變態」依 ownership 數子已經贏了而跟著停一手（B+74、W+88、W+88）；沒有任何不合法著手 |
| 模型載入時間 | 4.3 秒（從本機伺服器下載 29.8 MB＋建立 WASM 推論引擎；第二次開啟從 Cache API 讀取） |
| 建立推論引擎時的記憶體高峰 | 桌機約 590 MB；手機用的省記憶體模式約 450 MB（量化權重改用 DequantizeLinear 之前約 850 MB） |
| 每手平均思考時間 | 3.87 秒（時間上限 4 秒），平均每手 45 visits |
| 每秒推論次數 | 對局中 12.9 次／秒（WASM，3 執行緒，批次 8） |

以上數據是在沒有 GPU 的雲端容器（4 核 CPU、headless Chromium，WASM 3 執行緒）量測，所以 visits 沒有達到 WASM 100 的目標；一般筆電的 CPU 核心較多、單核也較快，用 WebGPU 時更快。在自己的電腦上用 Chrome 開啟 `tests/nn-benchmark.html` 就能量測載入時間、每手思考時間與每秒推論次數。

**模型轉換與量化**

KataGo 的原始模型（`.bin.gz`）以 `tools/katago_to_onnx.py` 照 KataGo 原始碼重建成 ONNX（批次大小可變，Mish 拆成基本運算、BatchNorm 併入卷積）。float32 的 ONNX 有 105 MB，超過 GitHub 單檔 100 MB 的限制，所以要量化。比較過的方式（與 float32 比較，22 個盤面的最大誤差）：

| 方式 | 大小 | policy | 勝率 | 領先目數 | ownership | WebGPU |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| float32（未量化） | 105.1 MB | — | — | — | — | ✔ |
| float16 | 約 53 MB | 7.4e-4 | 1.5e-3 | 0.04 目 | 2.3e-3 | ✔ |
| onnxruntime `quantize_dynamic`（uint8） | 26.6 MB | 9e-2 | 9e-2 | 20 目 | 0.46 | ✘ |
| 只量化權重、每個輸出通道一組（uint8） | 26.6 MB | 4e-2 | 4e-2 | 3 目 | 0.1 | ✔ |
| **只量化權重、每 32 個權重一組（uint8，採用）** | **29.8 MB** | 1.4e-2 | 4.4e-3 | 0.24 目 | 2.3e-2 | ✔ |

`quantize_dynamic` 會把每一層的激發值也動態量化，18 個殘差區塊後誤差累積到勝率差 9%、領先目數差 20 目，而且產生的 ConvInteger 不能在 WebGPU 上執行，所以沒有採用。改用 `tools/quantize_weights.py`：殘差主幹的卷積權重（佔全部權重的 99%）每 32 個一組存成 uint8，各組有自己的 scale（float16 精度）與 zero point；還原用一個 DequantizeLinear（opset 21 的分塊量化），推論仍是 float32。檔案小於 40 MB，不需要改用較小的網路。

最早的版本用 Cast／Sub／Mul 還原權重，onnxruntime 建立 session 時會把它們常數摺疊成 float32，瀏覽器記憶體高峰約 850 MB，在 iPhone 上實際遇過分頁當掉並自動重新整理。改用 DequantizeLinear 後，onnxruntime 預設不會把它常數摺疊：記憶體裡只放 uint8 權重、每次推論才還原，高峰降到約 450 MB，但 WASM 的推論慢約 15～30%，所以只在手機、平板等記憶體少的裝置這樣做（省記憶體模式）。桌機用 WASM 時設定 `session.disable_quant_qdq`，讓 onnxruntime 在建立 session 時把它摺疊成 float32 權重，高峰約 590 MB、速度和原本相同。WebGPU 在 GPU 上還原權重很快，一律不摺疊，整張圖都在 GPU 上執行。

**程式合成的音樂與音效**

- 落子聲（帶通濾波的噪音敲擊加上低頻悶響，每次音高略有不同）、提子（上行音階）、非法手、停一手、按鈕、開局、勝利、落敗
- 背景音樂：以五聲音階（宮商角徵羽）作曲，pad 和弦墊底，主旋律以 Karplus-Strong 撥弦合成，經 ConvolverNode 加上殘響，無縫循環
- 背景音樂與音效可分別調整音量與靜音，設定會保存
- 瀏覽器規定要有使用者互動後才能播放聲音，因此開頭有「點擊開始」畫面，點擊後才建立 AudioContext

## 檔案結構

```
1142927-FinalTerm-Go/
├── index.html             頁面結構：對局畫面、主選單、各種對話框
├── coi-serviceworker.js   讓 GitHub Pages 也能 cross-origin isolation（「變態」的 WASM 多執行緒需要）
├── css/
│   └── style.css          樣式、響應式版面、CSS 動畫
├── js/
│   ├── main.js            進入點：串接各模組、輸入處理、存檔、遊戲流程
│   ├── rules.js           規則引擎：棋盤、棋串與氣、提子、自殺、Zobrist 雜湊、數子法計分
│   ├── game.js            對局狀態：輪替、歷史與悔棋、停一手、認輸、點死子、序列化
│   ├── ai.js              電腦對手（簡單／普通）與自動判斷死子
│   ├── ai-client.js       主執行緒與 Web Worker 之間的溝通（思考、停止、進度回報）
│   ├── ai-worker.js       「困難」的 Web Worker：分段搜尋並回報進度
│   ├── mcts.js            MCTS（UCT + RAVE）搜尋、先驗知識、認輸與停一手判斷、死子估計
│   ├── fastboard.js       MCTS 專用的快速棋盤與啟發式隨機對局
│   ├── nn-worker.js       「變態」的 Web Worker：下載與快取模型、onnxruntime-web 推論（WebGPU／WASM）
│   ├── puct.js            「變態」的 PUCT 搜尋：批次推論、8 種對稱、樹重用、停一手判斷
│   ├── nn-features.js     KataGo 的輸入特徵（22 個平面＋19 個全域）、對稱變換與輸出後處理
│   ├── kata-board.js      移植自 KataGo 的棋盤：征子搜尋、Benson 活棋判斷、全局同形用的雜湊
│   ├── renderer.js        Canvas 棋盤繪製與棋盤上的動畫、提子粒子與彩帶
│   ├── tween.js           補間動畫與緩動函式
│   ├── ui.js              面板、選單、對話框、設定、圖解、終局結果
│   └── audio.js           Web Audio API 音效與背景音樂
├── tests/
│   ├── rules.test.html    自動執行的規則測試頁
│   ├── ai-benchmark.html  「困難」的驗證頁：速度、戰術題、對「普通」自動對戰
│   ├── ai-bench-worker.js 驗證頁使用的 Worker（一個 Worker 跑一局）
│   ├── ai-tactics.js      戰術測試題
│   ├── nn-test.html       神經網路推論驗證：特徵與輸出對照 Python 參考值
│   ├── nn-reference.json  Python＋onnxruntime 算出的參考值（22 個盤面）
│   └── nn-benchmark.html  「變態」對「困難」自動對戰，量測載入時間、思考時間與推論速度
├── models/
│   ├── kata9x9-b18c384nbt.onnx  KataGo 9 路網路（量化後 29.8 MB）
│   └── LICENSE-KataGo.txt       模型來源與 KataGo 授權
├── vendor/
│   └── onnxruntime-web/   onnxruntime-web 1.31.1（WebGPU＋WASM 版，未修改）與授權
├── tools/                 模型轉換工具（Python，只在製作模型時使用）
│   ├── katago_to_onnx.py  KataGo .bin.gz → ONNX
│   ├── quantize_weights.py 主幹卷積權重的 uint8 分組量化
│   └── make_nn_reference.py 產生 tests/nn-reference.json，並可和 KataGo 引擎本身比對
├── docs/                  README 截圖
├── README.md
├── .nojekyll              讓 GitHub Pages 直接提供原始檔案
└── .gitignore
```

## 技術說明

- **不需建置**：所有程式都是瀏覽器原生的 ES Modules，沒有 npm、打包工具或外部 CDN；字型使用系統字型堆疊。ES Modules 不能從 `file://` 載入，直接雙擊 `index.html` 時頁面會顯示提示，請改用下方的本機伺服器
- **規則引擎**（`rules.js`）：棋盤是 `Uint8Array`；棋串與氣以 BFS 計算。Zobrist 雜湊由兩個 32 位元整數組成（以固定種子產生），落子時以 XOR 增量更新，用來判斷全局同形。棋盤物件不會被原地修改，悔棋只需保存每一手之前的快照
- **存檔**：只存棋譜（每一手的落點）、死子標記和用時，讀檔時重播棋譜，所以重新整理後也能繼續悔棋
- **繪製**（`renderer.js`）：Canvas 2D，依 `devicePixelRatio` 調整解析度並把線條對齊實體像素，在高解析度螢幕上也很清晰。木紋、格線、座標和棋子圖樣先畫在離屏 Canvas 快取，每一影格只合成動態部分；白子有 6 種不同紋理隨機使用
- **動畫**（`tween.js`）：所有補間共用一個 requestAnimationFrame 迴圈，每個補間回傳 Promise，方便以 async/await 串接；關閉動畫時直接跳到終點
- **電腦對手**（`ai.js`）：隨機對局使用外圍多一圈的快速棋盤，計算鄰點時不必判斷邊界；以隨機對局估計每點歸屬，用來判斷何時停一手和哪些棋子是死子
- **Web Worker**（`ai-client.js`、`ai-worker.js`）：Worker 以 ES Module 形式載入，每 40ms 一段搜尋，每 120ms 回報一次進度（勝率、前 3 個候選點、地盤預測）；換手時延用搜尋樹，悔棋或開新局時會先停止思考
- **神經網路**（`nn-worker.js`、`puct.js`、`nn-features.js`、`kata-board.js`）：模型以 `fetch` 串流下載並回報進度，存進 Cache API（換模型時改快取版本號，舊快取自動刪除）；快取的檔案損毀時會刪除後重新下載。所有推論排隊依序執行，WebGPU 固定批次大小以免每種大小都重新編譯。輸出照 KataGo 的 `nneval.cpp` 後處理：policy 只在合法手上做 softmax、勝率由勝／負 logit 計算（這套規則不會有無勝負）、領先目數乘以 20、ownership 取 tanh。實測發現網路的 ownership 會受停一手紀錄影響：剛好停一手、輪到死子的主人下時，網路會以「盤上的子都算活」（Tromp-Taylor）來預測，例如黑地裡的白死子會被判成白的。所以判定死子、決定要不要停一手時，一律用去掉結尾停一手的盤面評估。特徵編碼若有錯，AI 只會默默變弱、不會出現錯誤訊息，所以先以 Python 版和 KataGo 引擎比對，再讓 JS 版逐一對照 Python 版
- **音訊**（`audio.js`）：音效與音樂分別經過各自的音量節點與共用的殘響（以程式產生脈衝響應），最後經過壓縮器輸出；背景音樂以預先排程（look-ahead scheduling）對齊音訊時鐘，循環時不會有接縫；分頁切到背景時暫停音訊
- **瀏覽器支援**：Chrome、Edge、Firefox 最新版；1366×768 以上的桌機螢幕與手機直向／橫向

## 本機執行

ES Modules 需要透過 HTTP 載入，任選一種方式啟動本機伺服器：

```bash
python -m http.server 8000
# 或 npx serve .
```

然後開啟 <http://localhost:8000/>；規則測試在 <http://localhost:8000/tests/rules.test.html>，開啟後會自動執行並顯示每一項的通過／失敗（共 37 項，涵蓋提子、自殺、劫、停一手終局、計分、悔棋、存檔與電腦對手）。

「困難」的驗證頁在 <http://localhost:8000/tests/ai-benchmark.html>，開啟後自動量測每秒 playout 數、跑戰術題，再和「普通」自動對戰 20 局（黑白交換），最後顯示結果與每手平均思考時間。網址參數可調整：`?games=20&secs=3&workers=3`（局數、每手秒數、同時執行的 Worker 數）。完整跑完約需 15 分鐘。

「變態」有兩個驗證頁：

- <http://localhost:8000/tests/nn-test.html>：特徵編碼必須和 `tests/nn-reference.json` 完全相同，推論輸出誤差小於 1e-3。`?backend=wasm` 或 `?backend=webgpu` 可指定推論後端，`?lowMemory=1`／`0` 指定是否用省記憶體模式（預設和遊戲相同）
- <http://localhost:8000/tests/nn-benchmark.html>：「變態」對「困難」自動對戰 10 局（黑白交換），並量測模型載入時間、每手思考時間與每秒推論次數。網址參數：`?games=10&secs=4&hard=3&backend=auto`，另可加 `lowMemory=1`／`0`

第一次開啟時 `coi-serviceworker.js` 會註冊 Service Worker 並自動重新整理一次，之後頁面就是 cross-origin isolated，WASM 可以用多執行緒。

### 重新產生模型（選用）

需要 Python 3、`numpy`、`onnx`、`onnxruntime`，以及 [KataGo 原始碼](https://github.com/lightvector/KataGo)（產生參考值時用到它的 `python/katago/game/board.py`）：

```bash
# 從 KataGo release v1.13.2-kata9x9 下載 kata9x9-b18c384nbt-20231025.bin.gz
python tools/katago_to_onnx.py kata9x9-b18c384nbt-20231025.bin.gz kata9x9-fp32.onnx
python tools/quantize_weights.py kata9x9-fp32.onnx models/kata9x9-b18c384nbt.onnx
python tools/make_nn_reference.py --katago-python <KataGo>/python \
    --model models/kata9x9-b18c384nbt.onnx --out tests/nn-reference.json \
    --fp32 kata9x9-fp32.onnx --katago <katago 執行檔> --katago-model kata9x9-b18c384nbt-20231025.bin.gz
```

最後一步的 `--katago` 是選用的：會用 KataGo 的 GTP 指令 `kata-raw-nn` 對同一批盤面求值，確認「特徵編碼＋模型轉換」和 KataGo 本身一致。

## 部署到 GitHub Pages

```bash
git init
git add .
git commit -m "1142927-FinalTerm 九路圍棋"
git branch -M main
git remote add origin https://github.com/<帳號>/1142927-FinalTerm-Go.git
git push -u origin main
```

接著在 GitHub 儲存庫的 **Settings → Pages** 中，Source 選 **Deploy from a branch**，Branch 選 **main**、資料夾選 **/ (root)**，儲存後約一分鐘即可在 `https://<帳號>.github.io/1142927-FinalTerm-Go/` 開始遊玩。（免費帳號的 GitHub Pages 需要公開儲存庫。）

## 致謝與授權

- **KataGo**：「變態」使用的神經網路來自 David J Wu（lightvector）與貢獻者的 [KataGo](https://github.com/lightvector/KataGo)，模型是官方 release [v1.13.2-kata9x9](https://github.com/lightvector/KataGo/releases/tag/v1.13.2-kata9x9) 的 9 路專用網路 `kata9x9-b18c384nbt-20231025.bin.gz`，轉換成 ONNX 並量化後放在 `models/`。KataGo 以 MIT 授權釋出，授權全文與模型來源見 [`models/LICENSE-KataGo.txt`](models/LICENSE-KataGo.txt)。特徵編碼與後處理也參考了 KataGo 的原始碼。感謝 KataGo 作者公開這麼強的圍棋 AI 和完整的訓練成果
- **onnxruntime-web** 1.31.1（Microsoft，MIT 授權）：`vendor/onnxruntime-web/`，見其中的 `LICENSE`
- **coi-serviceworker** 0.1.7（Guido Zuidhof，MIT 授權）：`coi-serviceworker.js`，授權聲明在檔案開頭

## 聲明

音效與音樂皆以 Web Audio API 程式合成，專案中沒有任何音訊檔案。
