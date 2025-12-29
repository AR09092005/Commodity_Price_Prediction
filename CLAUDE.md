# CLAUDE.md - AI Assistant Guide

## Project Overview

**Commodity Price Prediction** is a deep learning project that uses LSTM (Long Short-Term Memory) neural networks to forecast commodity prices. This is an educational/demonstration project designed to run in Google Colab, showcasing time series forecasting with multivariate outputs.

**Key Characteristics:**
- Single Jupyter notebook implementation
- Google Colab-optimized workflow
- LSTM-based time series forecasting
- Multivariate prediction (multiple commodities simultaneously)
- Educational/demo-focused (not production-ready)

---

## Repository Structure

```
Commodity_Price_Prediction/
├── .git/                      # Git repository
├── .gitignore                 # Standard Python gitignore
├── README.md                  # User-facing documentation
├── CLAUDE.md                  # This file (AI assistant guide)
└── CommodityPrice.ipynb       # Main notebook (~1MB)
```

**Important Notes:**
- No separate Python modules or packages
- No requirements.txt (dependencies installed in notebook)
- No data files in repo (uploaded dynamically via Colab)
- No saved model artifacts
- Single entry point: `CommodityPrice.ipynb`

---

## Technology Stack

### Core Dependencies
- **TensorFlow 2.19.0** - Deep learning framework
- **Keras** (via TensorFlow) - Neural network API
- **scikit-learn** - Data preprocessing (MinMaxScaler)
- **pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Matplotlib** - Visualization

### Runtime Environment
- **Google Colab** - Primary execution environment
- **Python 3.11+** - Runtime version
- Uses `google.colab.files` for data upload

### Installation
Dependencies are installed via the first cell in the notebook:
```python
!pip install tensorflow
```

**No requirements.txt exists** - all dependencies are managed within the notebook.

---

## Data Pipeline

### Expected Data Format

The notebook expects a CSV file named `FINAL_USO.csv` with:
- A `Date` column (used as index)
- Multiple commodity price columns containing one of:
  - `_Price` suffix
  - `Close` substring
  - `Adj` substring (adjusted close)

Example columns: `Gold_Price`, `Oil_Close`, `Adj_Silver`, etc.

### Data Processing Workflow

```
1. Upload CSV via Colab interface
   ↓
2. Load with pandas
   ↓
3. Drop completely empty columns
   ↓
4. Set Date as index (if present)
   ↓
5. Auto-select price columns (pattern matching)
   ↓
6. Drop rows with NaN values
   ↓
7. MinMax scaling to [0, 1]
   ↓
8. Create sequences (lookback=100)
   ↓
9. 80/20 train/test split (temporal, no shuffle)
```

**Critical Pattern:**
```python
# Auto-detect commodity price columns
commodities = [col for col in df.columns if '_Price' in col or 'Close' in col or 'Adj' in col]
```

This is **dynamic** - the model adapts to the number of commodities in the CSV.

---

## Model Architecture

### Network Design

```
Input: (batch_size, 100, num_commodities)
    ↓
LSTM(64 units, return_sequences=False)
    ↓
Dropout(0.1)
    ↓
Dense(num_commodities)
    ↓
Output: (batch_size, num_commodities)
```

### Hyperparameters

| Parameter | Value | Location |
|-----------|-------|----------|
| Lookback window | 100 days | `create_sequences()` |
| LSTM units | 64 | Model definition |
| Dropout rate | 0.1 | Model definition |
| Epochs | 50 | `model.fit()` |
| Batch size | 32 | `model.fit()` |
| Train/test split | 80/20 | Sequence splitting |
| Optimizer | Adam | `model.compile()` |
| Loss function | MSE | `model.compile()` |

**Note:** These are hardcoded with no configuration file.

### Sequence Creation Logic

```python
def create_sequences(data, lookback=10):
    X, y = [], []
    for i in range(len(data)-lookback-1):
        X.append(data[i:i+lookback])      # Last N days
        y.append(data[i+lookback])        # Next day (target)
    return np.array(X), np.array(y)
```

**Key Insight:** Uses a sliding window approach where 100 days of history predict day 101.

---

## Development Workflow

### Notebook Cell Structure

The notebook has **17 cells** (11 code, 6 markdown):

| Cells | Purpose |
|-------|---------|
| 0 | Install TensorFlow |
| 1 | Import libraries + load CSV |
| 2 | Data scaling |
| 3 | Sequence creation + train/test split |
| 4 | Model definition + training |
| 5 | Predictions + visualization |
| 6-16 | Git workflow instructions (metadata) |

### Execution Order

**Must be run sequentially** - cells depend on previous state.

1. **Setup** (Cell 0): Install dependencies
2. **Data Loading** (Cell 1): Upload CSV and load data
3. **Preprocessing** (Cells 2-3): Scale and create sequences
4. **Training** (Cell 4): Train LSTM model
5. **Evaluation** (Cell 5): Generate predictions and plots

### Typical Development Session

```bash
# 1. Open in Google Colab
# 2. Run All (Runtime > Run All)
# 3. Upload FINAL_USO.csv when prompted
# 4. Wait for training to complete (~2-3 minutes)
# 5. Review prediction plots
```

---

## Key Patterns and Conventions

### Pattern 1: Dynamic Commodity Handling

```python
# Flexible column selection
commodities = [col for col in df.columns if '_Price' in col or 'Close' in col or 'Adj' in col]

# Output layer adapts to number of commodities
Dense(len(commodities))
```

**Benefit:** Same code works for 1 commodity or 100 commodities.

### Pattern 2: Proper Scaling

```python
# Fit scaler on raw data
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Inverse transform predictions for interpretability
y_pred = scaler.inverse_transform(y_pred_scaled)
```

**Benefit:** Prevents data leakage, ensures predictions are in original units.

### Pattern 3: Temporal Integrity

```python
# NO shuffling - preserves temporal order
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
```

**Benefit:** Respects time series nature, prevents future data leakage.

### Pattern 4: Multivariate Output

```python
# Single model predicts all commodities jointly
model = Sequential([
    LSTM(64, input_shape=(lookback, len(commodities))),
    Dropout(0.1),
    Dense(len(commodities))  # One output per commodity
])
```

**Benefit:** Captures cross-commodity correlations.

---

## AI Assistant Guidelines

### When Making Changes

#### DO:
- Preserve the multivariate output design (critical feature)
- Maintain temporal ordering (no shuffling)
- Keep the dynamic commodity selection pattern
- Use proper scaling (fit/transform/inverse workflow)
- Test changes in Google Colab environment
- Add error handling for missing columns or invalid data
- Consider adding validation metrics (MAE, RMSE, MAPE)
- Add random seeds for reproducibility if modifying training

#### DON'T:
- Shuffle time series data (breaks temporal structure)
- Hardcode commodity names (defeats dynamic selection)
- Skip scaling or scale incorrectly
- Break Colab compatibility (avoid local file system operations)
- Remove the lookback window concept
- Change model architecture without understanding LSTM requirements

### Common Enhancement Requests

#### "Improve model performance"
Suggested improvements:
1. Increase LSTM units (64 → 128 or 256)
2. Stack multiple LSTM layers
3. Use Bidirectional LSTM
4. Add more dropout or L2 regularization
5. Tune lookback window (currently 100 days)
6. Implement early stopping
7. Add batch normalization

#### "Add evaluation metrics"
Implement in Cell 5 after predictions:
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

for i, col in enumerate(commodities):
    mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
    rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
    print(f"{col}: MAE={mae:.4f}, RMSE={rmse:.4f}")
```

#### "Save the model"
Add after training (Cell 4):
```python
model.save('commodity_price_model.keras')

# To load later:
# from tensorflow.keras.models import load_model
# model = load_model('commodity_price_model.keras')
```

#### "Make it work outside Colab"
Replace Cell 1:
```python
# Instead of:
uploaded = files.upload()
df = pd.read_csv(io.BytesIO(uploaded['FINAL_USO.csv']))

# Use:
df = pd.read_csv('FINAL_USO.csv')
```

### Understanding the Model Output

The training output shows:
- **Epoch 1-10:** Rapid loss decrease (model learning basic patterns)
- **Epoch 10-30:** Slower convergence (fine-tuning)
- **Epoch 30-50:** Stabilization (convergence)
- **Validation loss:** Tracks training loss closely (good generalization)

**Healthy signs:**
- `val_loss` decreases over time
- `val_loss` stays close to `loss` (no severe overfitting)
- Final validation loss < 0.001 (good for normalized data)

**Warning signs:**
- `val_loss` increasing while `loss` decreases → overfitting
- `val_loss` >> `loss` → overfitting
- Both losses plateauing early → underfitting

---

## Testing and Validation

### No Automated Tests
Currently, there are **no unit tests or integration tests**.

### Manual Validation Workflow
1. Train model on known dataset
2. Visually inspect plots (Cell 5)
3. Check if predictions follow actual trends
4. Verify all commodities are predicted
5. Ensure no runtime errors

### Suggested Test Additions

Create a test cell after Cell 5:
```python
# Validation checks
assert y_pred.shape == y_true.shape, "Prediction shape mismatch"
assert not np.isnan(y_pred).any(), "NaN in predictions"
assert not np.isinf(y_pred).any(), "Inf in predictions"
assert y_pred.shape[1] == len(commodities), "Wrong number of commodities"
print("All validation checks passed!")
```

---

## Git Workflow

### Current Branch
Development occurs on feature branches with the pattern:
```
claude/claude-md-{session-id}-{commit-id}
```

### Committing Changes

When making changes:
```bash
git add CommodityPrice.ipynb
git commit -m "Brief description of changes"
git push -u origin <branch-name>
```

**Important:**
- Commit messages should be descriptive
- One logical change per commit
- Push to the designated branch only

### Git Cells (6-16)
Cells 6-16 contain git workflow instructions but have **placeholder values**. These cells are for documentation purposes and won't execute correctly as-is.

---

## Known Limitations and Technical Debt

### Current Limitations

1. **No Error Handling:** Missing columns or wrong format causes crashes
2. **Hardcoded Hyperparameters:** No configuration system
3. **No Model Persistence:** Model not saved after training
4. **Colab-Dependent:** Uses `google.colab.files` (not portable)
5. **No Reproducibility:** Random seeds not set
6. **Missing Metrics:** No MAE, RMSE, MAPE, R² calculations
7. **Single Train/Test Split:** No cross-validation
8. **No Early Stopping:** Always trains for 50 epochs

### Improvement Opportunities

**High Priority:**
- Add error handling for data loading
- Implement model saving/loading
- Add evaluation metrics
- Set random seeds for reproducibility

**Medium Priority:**
- Make Colab-independent (optional)
- Add early stopping callback
- Implement hyperparameter configuration
- Add time series cross-validation

**Low Priority:**
- Create separate Python modules
- Add unit tests
- Implement ensemble methods
- Add advanced preprocessing (detrending, seasonality)

---

## File-Specific Guidance

### CommodityPrice.ipynb:712
**Does not exist** - notebook uses cell-based structure, not line numbers.

### Referencing Notebook Content
Use format: `CommodityPrice.ipynb:cell-{id}`

Examples:
- Model definition: `CommodityPrice.ipynb:cell-4`
- Data loading: `CommodityPrice.ipynb:cell-1`
- Sequence creation: `CommodityPrice.ipynb:cell-3`

---

## Environment Variables and Secrets

**None currently used.**

If adding API-based data fetching or cloud storage:
- Use Colab Secrets: `userdata.get('SECRET_NAME')`
- Never commit credentials to the repository
- Document required secrets in README.md

---

## Debugging Tips

### Common Issues

**Issue:** `KeyError: 'Date'`
- **Cause:** CSV doesn't have a Date column
- **Fix:** Remove `if 'Date' in df.columns` check or ensure CSV has Date column

**Issue:** `ValueError: No columns to parse from file`
- **Cause:** No columns match `_Price`, `Close`, or `Adj` patterns
- **Fix:** Verify CSV column names or modify pattern matching logic

**Issue:** `ValueError: Input 0 of layer "lstm" is incompatible with the layer`
- **Cause:** Sequence shape mismatch
- **Fix:** Check `lookback` parameter and data dimensions

**Issue:** Model predictions are all similar values
- **Cause:** Poor convergence or underfitting
- **Fix:** Increase epochs, adjust learning rate, or add more LSTM layers

### Debugging Workflow

1. **Print Data Shapes:**
   ```python
   print(f"Data shape: {data.shape}")
   print(f"X_train shape: {X_train.shape}")
   print(f"y_train shape: {y_train.shape}")
   ```

2. **Check Scaling:**
   ```python
   print(f"Scaled data range: [{data_scaled.min()}, {data_scaled.max()}]")
   ```

3. **Verify Commodities:**
   ```python
   print(f"Detected commodities: {commodities}")
   print(f"Number of commodities: {len(commodities)}")
   ```

4. **Monitor Training:**
   ```python
   # Already included in model.fit() with verbose=1
   ```

---

## Performance Considerations

### Training Time
- **Typical:** 2-3 minutes for 50 epochs on Colab (CPU)
- **With GPU:** ~30-60 seconds
- **Factors:** Dataset size, number of commodities, batch size

### Memory Usage
- **Typical:** ~500MB-1GB for moderate datasets
- **Critical Factor:** Sequence length × number of samples
- **If OOM:** Reduce lookback window or batch size

### Optimization Tips

**Faster Training:**
- Enable GPU runtime in Colab (Runtime > Change runtime type > GPU)
- Increase batch size (32 → 64 or 128)
- Use early stopping to avoid unnecessary epochs

**Better Predictions:**
- Increase lookback window (100 → 150 or 200)
- Add more LSTM layers or units
- Normalize per-commodity instead of globally

---

## Version History and Migration

### Current State
- Single notebook implementation
- No version tracking for model architecture
- No backward compatibility concerns

### If Refactoring to Modules

When converting to a proper Python package:

```
commodity_prediction/
├── data/
│   ├── __init__.py
│   ├── loader.py          # Data loading logic
│   └── preprocessor.py    # Scaling and sequence creation
├── models/
│   ├── __init__.py
│   └── lstm_model.py      # Model architecture
├── train.py               # Training script
├── predict.py             # Inference script
├── config.yaml            # Hyperparameters
└── requirements.txt       # Dependencies
```

---

## Related Resources

### Documentation
- **TensorFlow Keras Guide:** https://www.tensorflow.org/guide/keras
- **LSTM Tutorial:** https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM
- **Time Series Forecasting:** https://www.tensorflow.org/tutorials/structured_data/time_series

### Similar Projects
- Look for LSTM time series forecasting tutorials
- Stock price prediction notebooks
- Weather forecasting with RNNs

---

## Quick Reference

### Essential Commands

```python
# Load and prepare data
df = pd.read_csv('FINAL_USO.csv')
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create sequences
X, y = create_sequences(data_scaled, lookback=100)

# Train model
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Make predictions
predictions_scaled = model.predict(X_test)
predictions = scaler.inverse_transform(predictions_scaled)
```

### Key Variables

| Variable | Type | Description |
|----------|------|-------------|
| `df` | DataFrame | Raw CSV data |
| `data` | DataFrame | Selected commodity columns |
| `data_scaled` | ndarray | MinMax normalized data |
| `X_train` | ndarray | Training sequences (80%) |
| `y_train` | ndarray | Training targets |
| `X_test` | ndarray | Test sequences (20%) |
| `y_test` | ndarray | Test targets |
| `model` | Sequential | Keras LSTM model |
| `history` | History | Training history object |

---

## Conclusion

This project is a **well-structured educational demonstration** of LSTM-based time series forecasting. It prioritizes clarity and simplicity over production-readiness. When assisting with this codebase:

1. **Preserve core patterns** (dynamic commodities, proper scaling, temporal integrity)
2. **Test in Colab** (primary environment)
3. **Add improvements incrementally** (don't over-engineer)
4. **Document changes clearly** (maintain educational value)
5. **Consider the audience** (learners, not production engineers)

This file should be updated whenever significant architectural changes are made to the notebook.

---

**Last Updated:** 2025-11-15
**Maintainer:** AI Assistant (Claude)
**Contact:** See repository README for contact information
