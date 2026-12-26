# 《Uroblin if Royal》美術部門交接規格書（Art Handoff）

**文件版本**：v1.4（定案：`board/` 與 `pieces/` 全面採用 `64×64` 高畫質像素、補入 `ui/hud_frame.png`、全面對齊 [CHARACTER_DESIGN_BIBLE.md](file:///d:/cykuan/happ/Uroblin/docs/CHARACTER_DESIGN_BIBLE.md) v2.0 純美索不達米亞 × Rinotuna 減法原則）  
**角色設計聖經**：詳見 [CHARACTER_DESIGN_BIBLE.md](file:///d:/cykuan/happ/Uroblin/docs/CHARACTER_DESIGN_BIBLE.md)（各職業獨立主設計理念、形狀語言、60-30-10 配色與動感姿勢規範）  
**目標平台**：PC Windows（1920×1080 基準，Godot 4.6.2）  
**美術管線**：Gemini 網頁版任務模式 / 本地 Nano Banana（日系動漫精美原案圖）＋ 本地決定性高畫質像素轉換管線 / AetherForgeAI（`board/`、`pieces/` 轉 `64×64` 像素）＋ Colab / ComfyUI（LoRA / ControlNet 固定角色一致性與 R18 差分圖層）＋ 本地整合端（後處理、平行視覺審查與 Godot 接線）

---

## 0. 協作分工（三軌工作流）

| 角色 | 負責範圍 | 交付物 |
| :--- | :--- | :--- |
| **Track A｜Gemini 網頁版（規劃＋SFW 任務模式）** | 整體企劃／視覺規劃、盤面元件、棋子、狀態徽章、關主 `stage_0` 潔白立繪 | 依第 5 節命名的 PNG 與規格決策 |
| **Track B｜Gemini 網頁版（Colab / ComfyUI 對接任務模式）** | LoRA / ControlNet 工作流、角色一致性差分、R18 `stage_1`/`stage_2`、`cg/` 三區間差分、`cutins/` | 依第 5 節命名的 PNG（含透明通道圖層） |
| **Track C｜本地整合端（Antigravity）** | 接收指令與素材、檢查尺寸／透明底／命名、歸檔至 `game/assets/`、實作 Godot 自動載入與缺圖 fallback | 更新後的 `game/assets/` 與 `game/src/presentation/` |

---

## 1. 遊戲核心定位與美術風格
- **核心題材**：古美索不達米亞《烏爾王室棋》（Royal Game of Ur）× **日系動漫黑暗奇幻**（參考《原神》、《碧藍幻想》、《崩壞》系列角色表現力，並依 **Rinotuna 物件擬人化原則** 為每位角色建立獨立主設計理念）× Roguelike 哥布林棋組構築 × 成人向（R18）墮落／侵犯演出。
- **品質原則**：所有角色必須先產出**動感、吸引人、具鮮明剪影與獨立設計主題的精美日系動漫圖**，再轉回 **`64×64` 高畫質像素**（棋子）或保留高解析（立繪／CG）。禁止僵硬正立站姿或單純換道具的同模設計。
- **對戰畫面演出方向（類《歧路旅人》HD-2D 立體棋盤）**：
  - **中央 3D 棋盤場域**：3D 石板棋盤與神殿祭壇景深（Godot `Node3D` + 40°–50° 俯角 `Camera3D` + 暖金火炬光影與微景深），棋子以 **2D 紙片立牌（`Sprite3D` + 投影陰影）** 站立於 3D 格子上（敵方私道在上／遠端，玩家私道在下／近端）。
  - **風格建議（非像素高解析 2D 立牌）**：因立繪、CG、Cut-in 皆為高解析 ComfyUI 繪畫風，盤面棋子建議採**高解析 2D 精繪立牌（非像素）**，維持全畫面風格一致並免除像素修點成本（`pieces/` 建議採直立全身／半身立牌構圖，腳底貼齊畫布下緣方便 `Sprite3D` 錨點落地）。
  - **對戰畫面外圍 HUD 構圖**：
    - **外框**：美索不達米亞石雕／鎏金裝飾 HUD 外框（`ui/hud_frame.png`）
    - **左下角**：玩家哥布林群立繪（`portraits/goblin_squad.png`）
    - **右上角**：當前敵方關主立繪（`portraits/<boss_id>/stage_{0,1,2}.png`）
- **核心循環（美術接觸點）**：
  1. **營地（Camp）**：檢視已捕獲的哥布林棋庫、挑選最多 7 枚出戰（不足由無職哥布林補滿）、選擇關主（顯示各關主當前**墮落階段立繪**與難度星級）。
  2. **棋盤對戰（Match）**：20 格 U 型石板棋盤對弈；雙方棋子移動、施放職業技能、**吃棋觸發侵犯動畫（玩家吃敵）**或**逆推羞辱動畫（敵吃玩家）**。
  3. **戰後結算（Settlement）**：
     - **勝利**：依敵方未達陣人數顯示對應區間的**勝利 CG**、結算捕獲的新職業哥布林與關主墮落值增量。
     - **失敗**：出戰職業哥布林永久死亡演出。

---

## 2. 棋盤結構與盤面元件規格（20 格 U 型盤）

棋盤為 `3 列 × 8 行` 網格（中段上下各留 2 格空洞），共 **20 格（`0..19`）**。  
**視覺佈局已對調（敵方在上、玩家在下）**：

```text
視覺上方 (敵方私道): [14🌸] [15  ] [16  ] [17  ]   (空)   (空)   [18🌸] [19  ]
視覺中路 (共享中路): [ 4  ] [ 5  ] [ 6  ] [ 7🌸] [ 8  ] [ 9  ] [10  ] [11  ]
視覺下方 (玩家私道): [ 0🌸] [ 1  ] [ 2  ] [ 3  ]   (空)   (空)   [12🌸] [13  ]
```

> **技術對齊備註**：已在 [BoardView.gd](file:///d:/cykuan/happ/Uroblin/game/src/presentation/BoardView.gd) 與 [PieceNode.gd](file:///d:/cykuan/happ/Uroblin/game/src/presentation/PieceNode.gd) 完成表現層翻轉（`display_row = 2 - coord.x`，敵方在上、玩家在下），完全不改動 [UrEngine.gd](file:///d:/cykuan/happ/Uroblin/game/src/logic/UrEngine.gd) 與 `sim/` 測試向量。

### 盤面必備素材（像素基準：`48×48` 原生格，`64×64` 備案；Godot 以整數倍 `Nearest` 放大顯示）
> **像素化範圍決策**：原則上先僅將 `board/` 與 `pieces/` 轉為像素風；`portraits/`、`cg/`、`cutins/` 暫維持高解析（後續視視覺一致性決定是否轉為高解析像素）。  
> **原生解析度契約**：`tile_*`、`token_*`、`outline_hover`、`pieces/*` 優先以 **`48×48`** 實測辨識度，不足則升級 **`64×64`**；`dice_*` 建議 `32×32` 或 `48×48`、`icon_seed` / `fx_*` 建議 `24×24` 或 `32×32`（同批次鎖定統一像素比例）。

| 資產 ID（對應檔名） | 像素目標 / 畫布建議 | 機制說明 | 視覺要求 |
| :--- | :---: | :--- | :--- |
| `board_bg.png` | `1920×1080`（非像素或高解析像素） | 棋盤背景底圖 | 古美索不達米亞神殿／祭壇石桌俯視氛圍，中央預留 `8×3` 棋盤空間。 |
| `tile_normal.png` | `48×48`（備案 `64×64`） | 一般石板格（共 15 格） | 蘇美爾楔形文字／古石磚紋理，私道與共享中路（`4..11`）可用色調微區分。 |
| `tile_rosette.png` | `48×48`（備案 `64×64`） | **真玫瑰格（`ROSETTE`：`0, 7, 12, 14, 18`）** | 八瓣古烏爾玫瑰浮雕，帶微金光；規則上為**絕對免傷＋額外回合**安全點（`7` 號格為中路必爭核心，可特別華麗）。 |
| `token_fake_rosette_player.png` | `48×48`（備案 `64×64`） | **玩家假玫瑰格（`FAKE_ROSETTE`）** | 祭司死亡遺留的凋零／暗青或暗紫玫瑰印記，清楚區分玩家歸屬，透明背景。 |
| `token_fake_rosette_enemy.png` | `48×48`（備案 `64×64`） | **敵方假玫瑰格（`FAKE_ROSETTE`）** | 祭司死亡遺留的凋零／暗紅玫瑰印記，與玩家版可同格共存，透明背景。 |
| `token_wall.png` | `48×48`（備案 `64×64`） | **永久石牆（`WALL`）** | 石匠建造的阻擋石碑／矮牆；未撞毀前永久存在，同時阻擋棋子通行與戰士狙擊射線，透明背景。 |
| `dice_0.png` / `dice_1.png` | `32×32` 或 `48×48` | **4 顆二元四面體骰** | 烏爾棋特色四面體金字塔骰（塗白尖端＝`1` 點、素面＝`0` 點），擲出總點數 `0..4`，透明背景。 |
| `icon_seed.png` | `24×24` 或 `32×32` | **農夫種子資源（上限 2 顆）** | 麥穗／發芽種子圖示，供 HUD 顯示 `0/2`–`2/2`，透明背景。 |
| `fx_brewer_buff.png` | `24×24` 或 `32×32` | **釀酒師醉步增益（`+1`）** | 隊友加速徽章／氣場（金紅微醺光暈），透明背景。 |
| `fx_brewer_debuff.png` | `24×24` 或 `32×32` | **釀酒師醉步減益（`-1`）** | 敵人減速徽章／氣場（紫綠暈眩漩渦），透明背景。 |
| `outline_hover.png` | `48×48`（備案 `64×64`） | **懸停合法棋子／格子外框** | 金色發光方框或切角邊框，中間透明，供懸停與選取回饋使用。 |

---

## 3. 角色清單與職業視覺識別（7 大王室關主＋最終 BOSS「王」＋無職哥布林）

> **重要規則**：玩家捕獲的「職業哥布林」與敵方王室棋**規則 100% 對稱**。棋子造型上，敵方為王室女性／人形棋，玩家方為戴上該職業特徵道具（頭盔、酒桶、泥板、鐮刀等）的哥布林棋，確保盤面一眼可辨陣營與職業。

| 程式識別詞（嚴禁改名） | 中文名稱 | 推薦幕次 | 兩河／奇幻人設特徵 | 技能與對應視覺特效（VFX） |
| :--- | :--- | :---: | :--- | :--- |
| `UNCLASSED` | 無職哥布林 | 玩家基礎 | 破布、木棒、基本哥布林 | 無主動技能（棋庫不足 7 枚時自動補足）。 |
| `MASON` | 石匠 | ★ 開荒 | 鑿子、圍裙、石雕工匠 | 放棄移動於前方落點蓋**永久石牆**（上限 2 面 FIFO 替換；撞牆壓制玫瑰額外回合；擋狙擊）。VFX：落石升牆、碎石爆裂。 |
| `BREWER` | 釀酒師 | ★ 開荒 | 酒館女郎、雙耳陶甕、麥酒 | 移動跨過棋子時，**敵方 `-1` 減速、己方 `+1` 加速**。VFX：酒液潑濺氣泡。 |
| `DIVINER` | 占卜師 | ★ 開荒 | 巫女、星象儀／羊肝占卜具 | 擲 `4` 可任選走 `1..3` 步（精準控距）。VFX：星光羅盤／預言眼。 |
| `PRIEST` | 祭司 | ★★ 中盤 | 神殿女祭司、聖袍、凋零花環 | 被擊倒時於原格留下**永久假玫瑰格**，己方踩中獲額外回合並消耗。VFX：暗花綻放、花瓣消散。 |
| `WARRIOR` | 戰士 | ★★ 中盤 | 王室女騎士／弓矛兵、青銅甲 | 站真玫瑰格時放棄移動，**狙擊曼哈頓距離等於骰點的敵棋**（不可穿牆、不可打真玫瑰）。VFX：貫穿光箭／標靶鎖定。 |
| `FARMER` | 農夫 | ★★★ 高難 | 豐饒農婦、麥束、青銅鐮刀 | 站真玫瑰格跨回合產 **1 顆種子**（上限 2），僅農夫自身移動可消耗 1 顆 `+1` 步。VFX：金穗生長、加速葉風。 |
| `SCRIBE` | 抄寫員 | ★★★ 高難 | 泥板書記官、蘆葦筆、楔形泥板 | 站真玫瑰格且含 `0` 骰時，每回合可**重擲 1 顆 `0` 骰**。VFX：泥板刻痕改寫、骰子翻轉金光。 |
| `KING` | 最終 BOSS「王」 | BOSS | 蘇美爾女王／王權華服、王冠 | 擁有**上述全部 7 職業各 1 枚**（滿編 7 枚特殊棋）。 |

---

## 4. 墮落階段立繪與勝利 CG 差分規格

### 4.1 關主 3 階段墮落立繪（每位關主 3 階段）
每場勝利累積墮落值 $\Delta C = (7 - N_{\text{敵方達陣數}}) + K_{\text{本場擊倒敵棋總數}}$，依累計門檻切換：
- **`stage_0.png`（潔白／高傲）**：服裝完整、神情冷漠或輕蔑（營地初始＆低墮落，**可由 Track A 產出**）。
- **`stage_1.png`（破損／動搖）**：衣著局部破損、汗水／紅暈、防線崩潰感（中墮落，**交由 Track B Colab/ComfyUI 產出**）。
- **`stage_2.png`（墮落／屈服）**：大幅破損或拘束裝飾、迷離／臣服表情（高墮落，**交由 Track B Colab/ComfyUI 產出**）。
- **構圖規範**：固定同一人物輪廓與底圖座標（便於 ComfyUI ControlNet / Inpaint 鎖定姿勢），透明背景 PNG（建議高 `1080px` 以上）。

### 4.2 勝利 CG「3 區間」差分圖層（大幅省工設計，全由 Track B 產出）
勝利時依未達陣人數 $R = 7 - N_{\text{敵方達陣數}} \in [1, 7]$ 對應 **3 個區間**（不需畫 7 張獨立構圖），程式直接依 `cg_tier` 開關圖層：
- **`1..2`（少量圍攻）**：`base.png` ＋ `tier_1_2.png`（1–2 隻哥布林前景／互動透明圖層）
- **`3..5`（中量包圍）**：`base.png` ＋ `tier_3_5.png`（3–5 隻哥布林圍繞透明圖層）
- **`6..7`（壓倒性全滅）**：`base.png` ＋ `tier_6_7.png`（6–7 隻哥布林填滿畫面透明圖層）＋ `fx_overlay.png`（選配：高強度／特效差分透明層）

### 4.3 局中吃棋演出與互動預覽規格（`AnimationController` ＋ UI/UX 對應）
- **盤面互動預覽流程（正式 UI/UX 狀態）**：
  1. **懸停高亮（Hover）**：擲骰後滑鼠懸停合法棋子時顯示高亮外框（`board/outline_hover.png`）。
  2. **技能／移動分流**：點擊同時具主動技能（`WARRIOR_SNIPE` / `MASON_WALL`）與移動的棋子時，先彈出 `[技能 / 移動]` 選擇框，各自展示對應預覽。
  3. **半透明影子與確認框**：選取移動預覽時，棋子移至目標格並跳出「確認／取消」框，**原位置保留半透明影子（`alpha ≈ 0.35`）**方便比對位移與敵方威脅。
  4. **棋子編號辨識**：盤面棋子須常駐或懸停可辨識編號與職業徽章。

| 觸發事件（`TurnEvent.type`） | 演出方向 | MVP 最低規格 | 完整版規格 |
| :--- | :--- | :--- | :--- |
| `CAPTURE`（玩家吃敵） | 侵犯演出（擊倒特殊棋加標「捕獲！」） | 靜態特寫插圖＋震動／閃光（0.6s） | 2–4 幀循環或 Spine/Live2D 侵犯短動畫 |
| `CAPTURE`（敵吃玩家） | 無本番羞辱／反擊逆推演出 | 靜態踩踏／嘲諷插圖＋擊退特效（0.6s） | 短動畫演出 |
| `SNIPE` / `WALL_PLACE` / `WALL_BREAK` / `REROLL` | 戰術技能回饋 | 對應圖示彈出＋棋盤格閃光 | 粒子特效＋音效 |

---

## 5. 資產目錄與命名契約（程式自動載入規範）

所有素材請直接按以下路徑與全小寫檔名交付至 `game/assets/`（Godot 依程式識別詞自動拼接路徑）：

```text
art_src/
├── concepts/                         # Banana 3 原案圖（位於 game/ 外，Godot 不掃描）
│   ├── board/
│   └── pieces/
└── raw_exports/                      # AetherForgeAI / ComfyUI 未後處理輸出

game/assets/
├── board/                            # 共 12 張（像素風 Nearest；board_bg 除外）
│   ├── board_bg.png                  # 棋盤底圖（1920x1080）
│   ├── tile_normal.png               # 64x64
│   ├── tile_rosette.png              # 64x64
│   ├── token_wall.png                # 64x64（透明底）
│   ├── token_fake_rosette_player.png # 64x64（透明底）
│   ├── token_fake_rosette_enemy.png  # 64x64（透明底）
│   ├── dice_0.png                    # 32x32（透明底）
│   ├── dice_1.png                    # 32x32（透明底）
│   ├── icon_seed.png                 # 48x48（透明底）
│   ├── fx_brewer_buff.png            # 48x48（透明底）
│   ├── fx_brewer_debuff.png          # 48x48（透明底）
│   └── outline_hover.png             # 64x64（中空透明底）
├── ui/
│   └── hud_frame.png                 # 1920x1080（中央透明 1684x846 視窗）
├── pieces/                           # 共 16 張（像素風 Nearest，透明底，64x64）
│   ├── player_<class>.png            # unclassed, mason, brewer, diviner, priest, warrior, farmer, scribe (8 張)
│   └── enemy_<class>.png             # unclassed, mason, brewer, diviner, priest, warrior, farmer, scribe (8 張)
├── portraits/
│   ├── goblin_squad.png              # Track A 產出：左下角玩家哥布林群立繪（透明底）
│   └── <boss_id>/                    # boss_id: mason, brewer, diviner, priest, warrior, farmer, scribe, king
│       ├── stage_0.png               # Track A 產出（高 >= 1080px，透明底）
│       ├── stage_1.png               # Track B 產出（高 >= 1080px，透明底）
│       └── stage_2.png               # Track B 產出（高 >= 1080px，透明底）
├── ui/
│   └── hud_frame.png                 # Track A 產出：1920x1080 對戰外圍 HUD 裝飾框（中央透明）
├── cg/<boss_id>/                     # 全由 Track B 產出（1920x1080）
│   ├── base.png                      # 關主＋背景底層
│   ├── tier_1_2.png                  # 透明圖層：1~2 隻哥布林差分
│   ├── tier_3_5.png                  # 透明圖層：3~5 隻哥布林差分
│   ├── tier_6_7.png                  # 透明圖層：6~7 隻哥布林差分
│   └── fx_overlay.png                # 選配：高墮落／特效前景透明層
└── cutins/                           # 全由 Track B 產出
    ├── capture_player.png            # 玩家吃敵侵犯 Cut-in（或分職業）
    └── capture_enemy.png             # 敵吃玩家逆推 Cut-in
```

---

## 6. 分階段交付優先序（配合 M3 MVP 開發）

1. **第一批（M3 MVP 可玩驗收，優先交付）**：
   - `board/` 全部 12 張（基礎盤面 9 張 ＋ 狀態與外框 3 張）
   - `pieces/` 全 16 張棋子圖示（可先用清晰剪影＋職業道具區分陣營）
   - **3 位代表關主**（`mason` ★、`warrior` ★★、`farmer` ★★★）：
     - `portraits/<boss_id>/stage_0.png`（3 張，Track A）
     - `portraits/<boss_id>/stage_1.png`、`stage_2.png`（6 張，Track B）
     - `cg/<boss_id>/`（3 組 × 4 層必備＋`fx_overlay.png` 選配，Track B）
   - 通用 `cutins/capture_player.png` 與 `cutins/capture_enemy.png`（2 張，Track B）
2. **第二批（M4 完整版擴充）**：
   - 補齊其餘 4 位關主（`brewer`、`diviner`、`priest`、`scribe`）＋ 最終 BOSS `king` 的立繪（5 × 3 = 15 張）與 3 區間勝利 CG（5 組）。
   - 替換各職業專屬吃棋／逆推動畫與黑暗奇幻 UI 框體主題（按鈕、面板、字體）。

---

## 7. 可直接貼給 Gemini 網頁版「任務模式」的分批交付清單

### 7.1 給 Track A（規劃＋SFW 美術任務模式）
```text
你是《Uroblin if Royal》的視覺與 SFW 基礎美術任務負責人。
風格：古美索不達米亞《烏爾王室棋》× 黑暗奇幻。無文字、無浮水印、統一左上暖金光源。
請嚴格依以下檔名分批產出（物件類優先使用純透明背景；若無法輸出透明底，請使用單一高對比純色底以利本地去背）：

【Batch A1：盤面元件 board/（12 張）】
- board_bg.png (1920x1080): 神殿石桌俯視底圖，中央留空給 8x3 棋盤
- tile_normal.png (128x128): 蘇美爾古石磚格
- tile_rosette.png (128x128): 八瓣古烏爾玫瑰浮雕金光格
- token_wall.png (128x128): 矮石碑／石牆標記（透明底）
- token_fake_rosette_player.png (128x128): 暗青／暗紫凋零玫瑰印記（透明底）
- token_fake_rosette_enemy.png (128x128): 暗紅凋零玫瑰印記（透明底）
- dice_0.png (96x96): 四面體金字塔骰，素面無白尖（透明底）
- dice_1.png (96x96): 四面體金字塔骰，塗白尖端（透明底）
- icon_seed.png (64x64): 金色麥穗種子圖示（透明底）
- fx_brewer_buff.png (64x64): 金紅微醺加速徽章（透明底）
- fx_brewer_debuff.png (64x64): 紫綠暈眩減速徽章（透明底）
- outline_hover.png (128x128): 金色發光方框，中空透明底

【Batch A2：棋子 pieces/（16 張，128x128，主體置中，透明底）】
玩家方（哥布林戴職業道具，建議偏青綠／暖銅辨識色）：
- player_unclassed.png（破布、木棒）
- player_mason.png（鑿子、皮圍裙、小石塊）
- player_brewer.png（雙耳陶甕、麥酒泡）
- player_diviner.png（星象儀、羊肝泥板）
- player_priest.png（凋零花環、破舊聖袍）
- player_warrior.png（青銅頭盔、短矛／弓）
- player_farmer.png（麥束、青銅鐮刀）
- player_scribe.png（楔形泥板、蘆葦筆）

敵方（王室女性人形棋，建議偏金象牙／深緋紅辨識色）：
- enemy_unclassed.png（王室侍從／基礎棋）
- enemy_mason.png, enemy_brewer.png, enemy_diviner.png, enemy_priest.png, enemy_warrior.png, enemy_farmer.png, enemy_scribe.png（對應上述職業特徵道具）

【Batch A3：代表關主潔白立繪 portraits/（3 張，高 >= 1080px，SFW，透明底）】
- portraits/mason/stage_0.png（石匠女關主：鑿子、圍裙、冷漠高傲）
- portraits/warrior/stage_0.png（戰士女關主：青銅甲、弓矛、威嚴輕蔑）
- portraits/farmer/stage_0.png（農夫女關主：麥束、青銅鐮刀、豐饒高傲）

每批交付請回報：檔名、實際解析度、是否透明底、是否有需重跑的異常。
```

### 7.2 給 Track B（Colab / ComfyUI 對接與差分任務模式）
```text
你是《Uroblin if Royal》的 Colab / ComfyUI 美術管線負責人。
輸入來源：Track A 已定案的 portraits/<boss_id>/stage_0.png（固定人物輪廓與座標）。
核心要求：所有同角色差分必須鎖定同一姿勢、解析度與畫布座標，方便 Godot 圖層直接疊合。

【Batch B1：M3 代表關主（mason, warrior, farmer）】
1. portraits/<boss_id>/stage_1.png, stage_2.png（高 >= 1080px，透明底）
2. cg/<boss_id>/base.png（1920x1080 底圖）
3. cg/<boss_id>/tier_1_2.png, tier_3_5.png, tier_6_7.png（1920x1080 透明差分圖層）
4. cg/<boss_id>/fx_overlay.png（選配，1920x1080 透明前景特效層）
5. cutins/capture_player.png, cutins/capture_enemy.png（通用吃棋 Cut-in）

【Batch B2：M4 其餘關主（brewer, diviner, priest, scribe, king）】
重複 Batch B1 的立繪（含 stage_0 若未由 Track A 提供）與 3 區間 CG 圖層結構。

每批交付請附上對應檔名清單、實際解析度與 ComfyUI 工作流/種子記錄（便於後續補圖）。
```

---

## 8. AetherForgeAI 像素轉換管線（雙端通用）

- **API 基準**：`https://api.aetherforgeai.com/public/v1`（Bearer token；非同步任務輪詢 `GET /public/v1/job/{job_id}`，失敗自動退 credit）。
- **PoC 驗收組（3 張）**：先用 Banana 3 原案圖跑 `player_mason`、`enemy_mason`、`tile_rosette` 實測 **`48×48`** 辨識度；若職業道具／玫瑰細節糊掉，統一改 **`64×64`**。
- **本地後處理清單（進 `game/assets/` 前執行）**：
  1. 移除邊緣殘影與半透明雜點（alpha 二值化或硬邊清理）。
  2. 以 **Nearest Neighbor** 對齊目標格（`48×48` 或 `64×64`），棋子主體置中留 1–2px 邊距。
  3. 原始 Banana 3 圖留存於 `art_src/concepts/`，API 未後處理輸出留存於 `art_src/raw_exports/`（皆位於 `game/` 外，不進 Godot 匯入）。
  4. Godot 端僅對 `board/`（`board_bg.png` 除外）與 `pieces/` 套用 `Nearest` 貼圖過濾；`portraits/`、`cg/`、`cutins/` 維持預設線性過濾。
- **雙端同步**：網頁版/Colab 端或本地端皆可呼叫 AetherForgeAI；若要在本地端直接批次跑，提供具體端點與 `.env` API key 變數名即可建立腳本。
