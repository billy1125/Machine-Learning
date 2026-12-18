# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 專案概述

個人機器學習自學與實作練習的筆記庫，包含 Jupyter Notebook 概念說明、從零實作的神經網路（CNN、RNN），以及線性代數與資料結構演算法的學習筆記。

## 環境設定

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 環境（Python 3.13）。套件清單記在 `pyproject.toml`，確切版本鎖在 `uv.lock`，虛擬環境建在專案根目錄的 `.venv/`（已列入 `.gitignore`）。`pyproject.toml` 設定 `python-preference = "only-managed"`，只使用 uv 自己下載的 Python，不會用到 Conda 或系統的 Python。

```bash
# 依 uv.lock 建立或更新環境（初次設定、拉下新版本後執行）
uv sync

# 啟動 Jupyter（不需要先 activate）
uv run jupyter lab

# 新增 / 移除套件（會同步更新 pyproject.toml 與 uv.lock）
uv add <套件名稱>
uv remove <套件名稱>

# 只在開發時用的工具放 dev 群組
uv add --dev <套件名稱>
```

VS Code 或其他編輯器開啟 Notebook 時，kernel 選 `.venv/bin/python`。舊的 Conda 指令筆記保留在 `env_setting/Conda Prompt.md`，已不是本專案的標準環境。

## 目錄結構

- **根目錄 `*.ipynb`**：主要 ML 主題的 Jupyter Notebook（迴歸、分類、模型評估、正規化、Softmax、Cox 比例風險模型等）
- **`Linear Algebra/`**：線性代數相關 Notebook（行列式、特徵值分解、高斯核、矩陣範數、正定矩陣等）
- **`Data Structures and Algorithms/`**：Python 基礎語法、資料結構（陣列、鏈結串列、堆疊、佇列、樹、圖）、排序與搜尋演算法
- **`python_code/`**：從零實作的神經網路 Python 程式碼
  - `CNN/`：完整 CNN 框架（層定義、訓練器、優化器、權重初始化）
  - `RNN/`：RNN 訓練範例
- **`modules/`**：共用 Python 模組（RNN 相關函式）
- **`Data/`**：訓練用資料集（CSV、MAT 格式）
- **`env_setting/`**：環境設定相關文件

## 從零實作架構（`python_code/`）

這部分是不依賴深度學習框架、純 NumPy 手刻的神經網路：

- **`functionsCnn.py`**：所有層定義（`Layer` 基底類別、`Dense`、`Conv`、`Pool`、`BatchNorm`、`Activation` 等），使用 `from init_weights import *` 載入初始化方法
- **`classCnn.py`**：`NeuralNetwork` 容器類別，管理層串接（`add_layer`）、前向傳播（`forward`/`__call__`）、反向傳播（`backward`）與正規化損失（`reg_loss`）
- **`classTrain.py`**：優化器基底類別 `Optimizer`（含 `zero_grad`/`step`/`regularization`）與子類別 `SGD`、`Adam`、`AdaGrad`、`RMSprop`
- **`init_weights.py`**：參數初始化方法（Kaiming uniform/normal、Xavier 等）
- **`cnnTrainExample.py`**：完整訓練範例

**執行注意事項**：CNN 相關腳本（`cnnTrainExample.py` 等）必須在 `python_code/CNN/` 目錄下執行，才能正確解析本地 import（`from classCnn import NeuralNetwork`、`from functionsCnn import *`），例如 `cd python_code/CNN && uv run python cnnTrainExample.py`（uv 會往上層找到專案的 `.venv`）。RNN 範例（`python_code/RNN/rnnTrainSimpleExample.py`）則需從專案根目錄執行，因為 `import modules.rnn as fr` 依賴根目錄的 `modules/` 套件。

## 資料集（`Data/`）

| 檔案 | 用途 |
|------|------|
| `mnist_train.csv` / `mnist_test.csv` | 手寫數字辨識（MNIST） |
| `Iris.csv` | 鳶尾花分類 |
| `heart_failure_clinical_records_dataset.csv` | 心臟衰竭臨床資料（存活分析） |
| `water.csv` / `water.mat` | 水質資料 |
| `Real estate.csv` | 房地產資料（迴歸） |
| `student-por.csv` | 學生成績資料 |
| `food_truck_data.csv` | 餐車銷售資料（簡單迴歸） |

## 使用的套件

版本下限以 `pyproject.toml` 為準，下表與其一致。

| 套件 | 版本下限 | 用途 |
|------|----------|------|
| `numpy` | ≥2.5.5 | 數值計算（從零實作神經網路的核心） |
| `pandas` | ≥2.3.3 | 資料載入與處理 |
| `matplotlib` | ≥3.11.2 | 資料視覺化與訓練曲線繪製 |
| `scipy` | ≥1.18.1 | 科學計算、統計分析 |
| `scikit-learn` | ≥1.10.0 | 模型評估、前處理、現成演算法對照 |
| `statsmodels` | ≥0.15.0 | 統計模型（線性迴歸、GLM） |
| `seaborn` | ≥0.13.2 | 統計圖表視覺化 |
| `sympy` | ≥1.14.0 | 符號運算 |
| `lifelines` | ≥0.30.3 | 存活分析（Cox 比例風險模型） |
| `semopy` | ≥2.3.11 | 結構方程模型 (SEM) |
| `factor-analyzer` | ≥0.5.1 | 因素分析 |
| `ahpy` | ≥2.1 | 層級分析法 (AHP) |
| `cvxpy` | ≥1.9.4 | 凸最佳化（最佳最差法 BWM 求解） |

開發群組 (`dev`)：`jupyterlab` ≥4.7.0、`ipykernel` ≥7.4.0。

Notebook 內殘留的 `!pip install ...` 儲存格不需要執行，套件已由 uv 安裝。
