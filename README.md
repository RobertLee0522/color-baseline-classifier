# 顏色段資料庫

這個工具會以 `clorbaseline` 內標註為 `1`、`1-2`、…、`5` 的照片建立基準色資料庫。新樣品照片會在 CIE Lab 色彩空間計算色差（ΔE），並回傳最接近的顏色段與是否接近交界。

## 建立基準資料庫

```powershell
python color_classifier.py build --references clorbaseline --database color_database.json
```

## 判斷新樣品

```powershell
python color_classifier.py classify "新樣品.png" --database color_database.json
```

## 最少操作的桌面介面

```powershell
python color_ui.py
```

開啟後只要按 **「選擇樣品照片」**。畫面會顯示大字色段、判斷是否明確、最近的色段，以及用綠框標示實際採樣位置。若資料庫不存在，程式會自動用本機 `clorbaseline` 的基準照片建立；基準照片更新後，可按 **「重新建立基準資料庫」**。

在 Windows 也可以直接雙擊 `start_color_ui.bat` 一鍵開啟。它會檢查所需套件；第一次缺少套件時會自動安裝，再啟動介面。

機器可讀結果：

```powershell
python color_classifier.py classify "新樣品.png" --json
```

## 拍攝規格（影響準確度）

目前基準圖的材料都位於畫面中央，工具會量測中央 30% × 30% 的區域，並排除邊緣、反光與髒污造成的極端像素。新照片必須讓樣品完全覆蓋這個中央區域。

請固定相機、距離、燈光、曝光與白平衡。若要宣稱「絕對色準」，每張照片都需要放入校正灰卡或 ColorChecker 並做色彩校正；否則本工具提供的是在同一拍攝條件下穩定、可重複的分段判斷。

目前的色段名稱直接使用檔名：`1`、`1-2`、`2`、`2-3`、`3`、`3-4`、`4`、`4-5`、`5`。日後只要加入同樣命名方式的基準圖並重新執行 `build` 即可更新資料庫。
