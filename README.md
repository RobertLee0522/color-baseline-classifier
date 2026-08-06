# 顏色段資料庫

這個工具會以 `goldenbaseline` 內標註為 `1`、`1-2`、…、`5` 的照片建立基準色資料庫。每張標準圖會自動尋找水平分界，分別保存上半與下半色塊的 CIE Lab 值。新樣品會與全部 18 個標準色塊計算色差（ΔE），回傳最接近的檔名群組及上／下半位置。

## 建立基準資料庫

```powershell
python color_classifier.py build --references goldenbaseline --database color_database.json
```

## 判斷新樣品

```powershell
python color_classifier.py classify "新樣品.png" --database color_database.json
```

## 最少操作的桌面介面

```powershell
python color_ui.py
```

開啟後只要按 **「選擇樣品照片」**。畫面會顯示最接近的檔名群組（例如 `1-2`）、對應的上半或下半色塊、樣品與標準的 RGB／HEX、標準色塊預覽、判斷信心度與最近五個標準色塊。若資料庫不存在，程式會自動用本機 `goldenbaseline` 的基準照片建立；基準照片更新後，可按 **「重新建立標準資料庫」**。

每次由 `start_color_ui.bat` 啟動時，程式都會檢查 `goldenbaseline` 的原始標準圖與 `roi_config.json`。只要圖片或手動框選設定有更新，就會在開啟 UI 前自動重建資料庫，因此主程式使用的一定是最新標準。

按 **「調整標準品量測框」** 可以開啟標準品設定介面。拖曳框內可移動量測區域，拖曳四角可改變大小；按 **「儲存並重建標準資料庫」** 後，座標會寫入 `goldenbaseline/roi_config.json`，後續重建都會優先使用手動框選設定。

在 Windows 也可以直接雙擊 `start_baseline_editor.bat`，一鍵開啟標準品框選介面。

在 Windows 也可以直接雙擊 `start_color_ui.bat` 一鍵開啟。它會先確認 Python 3.9 以上的環境（會自動尋找常見的 Anaconda 安裝位置），再檢查所需套件；第一次缺少套件時會自動安裝，再啟動介面。

機器可讀結果：

```powershell
python color_classifier.py classify "新樣品.png" --json
```

## 拍攝規格（影響準確度）

每張標準圖的水平分界位置不完全相同，因此程式會在影像高度 40%～62% 之間自動尋找最明顯的水平色彩轉換。分界上下各保留 1.2% 高度的間隔，再分別量測上半與下半色塊；各區域都會排除距初始 Lab 中位數最遠的 15% 像素，以降低反光與髒污影響。

`goldenbaseline` 的 `preview_*.png` 會用綠框與橘框顯示兩個實際量測區域。程式只讀取檔名完全符合色段（如 `3-4.png`）的原始圖，不會把預覽框算入標準色。新樣品目前視為單一色塊，量測影像中央 30% × 30%，再和所有標準圖的上下色塊逐一比對。

請固定相機、距離、燈光、曝光與白平衡。若要宣稱「絕對色準」，每張照片都需要放入校正灰卡或 ColorChecker 並做色彩校正；否則本工具提供的是在同一拍攝條件下穩定、可重複的分段判斷。

目前的色段名稱直接使用檔名：`1`、`1-2`、`2`、`2-3`、`3`、`3-4`、`4`、`4-5`、`5`。日後只要加入同樣命名方式的基準圖並重新執行 `build` 即可更新資料庫。
