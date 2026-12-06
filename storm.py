import os
import warnings
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "geomag_model.pth")


def load_and_prepare_data(start_year: int, end_year: int) -> pd.DataFrame:
  domain = "spdf.gsfc.nasa.gov"
  base_url = f"https://{domain}/pub/data/omni/low_res_omni/omni2_{{}}.dat"
  col_indices = [0, 1, 2, 14, 15, 16, 23, 24, 38, 40, 41]
  col_names = [
      "year",
      "doy",
      "hour",
      "bx_gsm",
      "by_gsm",
      "bz_gsm",
      "proton_density",
      "plasma_speed",
      "kp",
      "dst",
      "ae",
  ]

  dfs = []
  for year in range(start_year, end_year + 1):
    print(f"Загрузка {year} года...")
    try:
      df_y = pd.read_csv(
          base_url.format(year),
          sep=r"\s+",
          header=None,
          usecols=col_indices,
          names=col_names,
      )
      dfs.append(df_y)
    except Exception as e:
      print(f"Ошибка загрузки {year}: {e}")

  df = pd.concat(dfs, ignore_index=True)
  df["timestamp"] = (
      pd.to_datetime(df["year"], format="%Y")
      + pd.to_timedelta(df["doy"] - 1, unit="D")
      + pd.to_timedelta(df["hour"], unit="h")
  )
  df = df.set_index("timestamp").drop(columns=["year", "doy", "hour"])

  fill_values = {
      "bx_gsm": 999.9,
      "by_gsm": 999.9,
      "bz_gsm": 999.9,
      "proton_density": 999.9,
      "plasma_speed": 9999.0,
      "kp": 99,
      "dst": 99999,
      "ae": 9999,
  }
  for col, bad_val in fill_values.items():
    df[col] = df[col].replace(bad_val, np.nan)

  df["kp"] = df["kp"] / 10.0
  df = df.interpolate(method="linear", limit=3)

  df["bs"] = np.where(df["bz_gsm"] < 0, -df["bz_gsm"], 0.0)
  df["ey"] = -df["plasma_speed"] * df["bz_gsm"] * 1e-3
  df["p_dyn"] = 1.6726e-6 * df["proton_density"] * (df["plasma_speed"] ** 2)
  df["dst_diff1"] = df["dst"].diff(1)
  df["bz_diff1"] = df["bz_gsm"].diff(1)

  return df


class SpaceWeatherDataset(Dataset):

  def __init__(
      self,
      df: pd.DataFrame,
      feature_cols: list,
      target_cols: list,
      seq_len: int = 24,
      horizon: int = 6,
      scaler_x=None,
      scaler_y=None,
      fit_scalers: bool = False,
  ):
    self.seq_len = seq_len
    self.horizon = horizon
    self.timestamps = df.index

    X_raw = df[feature_cols].values
    Y_raw = df[target_cols].values

    if fit_scalers:
      self.scaler_x = StandardScaler()
      self.scaler_y = StandardScaler()
      valid_x = ~np.isnan(X_raw).any(axis=1)
      valid_y = ~np.isnan(Y_raw).any(axis=1)
      self.scaler_x.fit(X_raw[valid_x])
      self.scaler_y.fit(Y_raw[valid_y])
    else:
      self.scaler_x = scaler_x
      self.scaler_y = scaler_y

    X_scaled = self.scaler_x.transform(X_raw)
    Y_scaled = self.scaler_y.transform(Y_raw)

    self.X_windows = []
    self.Y_windows = []
    self.window_times = []

    for i in range(seq_len, len(df) - horizon + 1):
      x_win = X_scaled[i - seq_len : i]
      y_win = Y_scaled[i : i + horizon]

      if not np.isnan(x_win).any() and not np.isnan(y_win).any():
        self.X_windows.append(x_win)
        self.Y_windows.append(y_win)
        self.window_times.append(self.timestamps[i - 1])

    self.X_windows = np.array(self.X_windows, dtype=np.float32)
    self.Y_windows = np.array(self.Y_windows, dtype=np.float32)
    self.window_times = pd.to_datetime(self.window_times)

  def __len__(self):
    return len(self.X_windows)

  def __getitem__(self, idx):
    return self.X_windows[idx], self.Y_windows[idx]


class GeomagneticForecaster(nn.Module):

  def __init__(
      self,
      num_features: int,
      num_targets: int = 3,
      horizon: int = 6,
      hidden_dim: int = 128,
  ):
    super().__init__()
    self.horizon = horizon
    self.num_targets = num_targets

    self.conv1 = nn.Conv1d(
        in_channels=num_features, out_channels=64, kernel_size=3, padding=1
    )
    self.relu = nn.ReLU()
    self.dropout = nn.Dropout(0.2)

    self.gru = nn.GRU(
        input_size=64,
        hidden_size=hidden_dim,
        num_layers=2,
        batch_first=True,
        dropout=0.2,
    )

    self.fc = nn.Sequential(
        nn.Linear(hidden_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, horizon * num_targets),
    )

  def forward(self, x):
    x = x.transpose(1, 2)
    x = self.dropout(self.relu(self.conv1(x)))
    x = x.transpose(1, 2)

    out, _ = self.gru(x)
    last_hidden = out[:, -1, :]

    pred = self.fc(last_hidden)
    return pred.view(-1, self.horizon, self.num_targets)

def train_model(model, train_loader, val_loader, epochs=25, lr=1e-3):
  model.to(DEVICE)
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=3
  )
  criterion = nn.HuberLoss(delta=1.5)

  best_val_loss = float("inf")
  best_weights = None

  for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x_batch, y_batch in train_loader:
      x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
      optimizer.zero_grad()
      preds = model(x_batch)
      loss = criterion(preds, y_batch)
      loss.backward()
      optimizer.step()
      train_loss += loss.item() * len(x_batch)
    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
      for x_batch, y_batch in val_loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        val_loss += loss.item() * len(x_batch)
    val_loss /= len(val_loader.dataset)

    scheduler.step(val_loss)
    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_weights = model.state_dict().copy()

    if epoch % 5 == 0 or epoch == 1:
      print(
          f"Эпоха {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val"
          f" Loss: {val_loss:.4f}"
      )

  model.load_state_dict(best_weights)
  return model


def plot_storm_period(
    times, y_true_inv, y_pred_inv, start_str: str, end_str: str
):
  start_dt = pd.Timestamp(start_str)
  end_dt = pd.Timestamp(end_str)

  mask = (times >= start_dt) & (times <= end_dt)
  if mask.sum() == 0:
    print(
        f"Ошибка: за период с {start_str} по {end_str} нет данных в тестовой"
        " выборке (2024-2026)!"
    )
    return

  t_storm = times[mask]
  true_storm = y_true_inv[mask]
  pred_storm = y_pred_inv[mask]

  target_names = [
      "Индекс Dst (нТл)",
      "Индекс Kp (баллы)",
      "Индекс AE (нТл)",
  ]
  fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

  for idx, ax in enumerate(axes):
    actual_times = t_storm + pd.Timedelta(hours=1)
    ax.plot(
        actual_times,
        true_storm[:, 0, idx],
        color="black",
        linewidth=2.2,
        label="Реальные данные (OMNI)",
    )
    ax.plot(
        t_storm + pd.Timedelta(hours=1),
        pred_storm[:, 0, idx],
        color="#1f77b4",
        linestyle="--",
        linewidth=1.5,
        label="Прогноз +1 час",
    )
    ax.plot(
        t_storm + pd.Timedelta(hours=3),
        pred_storm[:, 2, idx],
        color="#ff7f0e",
        linestyle="-.",
        linewidth=1.5,
        label="Прогноз +3 часа",
    )
    ax.plot(
        t_storm + pd.Timedelta(hours=6),
        pred_storm[:, 5, idx],
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        label="Прогноз +6 часов",
    )

    ax.set_ylabel(target_names[idx], fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10)

  axes[0].set_title(
      f"Прогноз геомагнитной активности: {start_str} - {end_str} (CNN-GRU)",
      fontsize=14,
      fontweight="bold",
  )
  axes[2].set_xlabel("Время (UTC)", fontsize=12)
  axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y %H:%M"))
  plt.xticks(rotation=30)
  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  feature_cols = [
      "bx_gsm",
      "by_gsm",
      "bz_gsm",
      "bs",
      "proton_density",
      "plasma_speed",
      "ey",
      "p_dyn",
      "dst",
      "kp",
      "ae",
      "dst_diff1",
      "bz_diff1",
  ]
  target_cols = ["dst", "kp", "ae"]

  SEQ_LEN = 24
  HORIZON = 6

  model = GeomagneticForecaster(
      num_features=len(feature_cols), num_targets=3, horizon=HORIZON
  )

  if os.path.exists(MODEL_PATH):
    print(f"\nНайдена готовая модель: {MODEL_PATH}")
    print("Загрузка весов без повторного обучения...")
    checkpoint = torch.load(
        MODEL_PATH, map_location=DEVICE, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    scaler_x = checkpoint["scaler_x"]
    scaler_y = checkpoint["scaler_y"]

    df_test_raw = load_and_prepare_data(2024, 2026)
    test_df = df_test_raw[df_test_raw.index >= "2024-01-01"]
    test_ds = SpaceWeatherDataset(
        test_df,
        feature_cols,
        target_cols,
        SEQ_LEN,
        HORIZON,
        scaler_x,
        scaler_y,
    )
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

  else:
    print(
        "\nСохраненная модель не найдена. Запускаем полный цикл загрузки и"
        " обучения..."
    )
    df = load_and_prepare_data(2014, 2026)

    train_df = df[df.index < "2023-01-01"]
    val_df = df[(df.index >= "2023-01-01") & (df.index < "2024-01-01")]
    test_df = df[df.index >= "2024-01-01"]

    print("Формирование тензорных окон...")
    train_ds = SpaceWeatherDataset(
        train_df, feature_cols, target_cols, SEQ_LEN, HORIZON, fit_scalers=True
    )
    val_ds = SpaceWeatherDataset(
        val_df,
        feature_cols,
        target_cols,
        SEQ_LEN,
        HORIZON,
        train_ds.scaler_x,
        train_ds.scaler_y,
    )
    test_ds = SpaceWeatherDataset(
        test_df,
        feature_cols,
        target_cols,
        SEQ_LEN,
        HORIZON,
        train_ds.scaler_x,
        train_ds.scaler_y,
    )

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    print(f"\nОбучение модели на устройстве: {DEVICE}")
    model = train_model(model, train_loader, val_loader, epochs=25, lr=1e-3)

    scaler_x = train_ds.scaler_x
    scaler_y = train_ds.scaler_y

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler_x": scaler_x,
            "scaler_y": scaler_y,
        },
        MODEL_PATH,
    )
    print(f"\nМодель успешно сохранена в файл: {MODEL_PATH}")

  model.eval()
  all_preds, all_trues = [], []
  with torch.no_grad():
    for x_b, y_b in test_loader:
      preds = model(x_b.to(DEVICE)).cpu().numpy()
      all_preds.append(preds)
      all_trues.append(y_b.numpy())

  preds_scaled = np.concatenate(all_preds, axis=0)
  trues_scaled = np.concatenate(all_trues, axis=0)

  N = preds_scaled.shape[0]
  preds_inv = scaler_y.inverse_transform(preds_scaled.reshape(-1, 3)).reshape(
      N, HORIZON, 3
  )
  trues_inv = scaler_y.inverse_transform(trues_scaled.reshape(-1, 3)).reshape(
      N, HORIZON, 3
  )

  print("\n=== МЕТРИКИ НЕЙРОСЕТИ НА ТЕСТЕ (2024-2026) ===")
  for h_idx, h in enumerate([1, 3, 6]):
    print(f"\n--- Горизонт прогноза: +{h} ч. ---")
    for t_idx, name in enumerate(["Dst (нТл)", "Kp (баллы)", "AE (нТл)"]):
      y_t = trues_inv[:, h - 1, t_idx]
      y_p = preds_inv[:, h - 1, t_idx]
      rmse = root_mean_squared_error(y_t, y_p)
      corr, _ = pearsonr(y_t, y_p)
      print(f"  {name:<12} | RMSE: {rmse:7.2f} | Корреляция (R): {corr:.3f}")

  print("\n" + "=" * 55)
  print("ИНТЕРАКТИВНЫЙ ПРОСМОТР ГРАФИКОВ (Доступны 2024 - 2026 гг.)")
  print("Формат ввода даты: ГГГГ-ММ-ДД (например: 2024-05-10)")
  print("Чтобы выйти из программы, введите: выход")
  print("=" * 55)

  while True:
    start_input = input("\nВведите дату НАЧАЛА (или 'выход'): ").strip()
    if start_input.lower() in ["выход", "exit", "quit", "q"]:
      print("Работа завершена.")
      break

    end_input = input("Введите дату КОНЦА (например: 2024-05-13): ").strip()
    if end_input.lower() in ["выход", "exit", "quit", "q"]:
      print("Работа завершена.")
      break

    try:
      plot_storm_period(
          test_ds.window_times, trues_inv, preds_inv, start_input, end_input
      )
    except Exception as e:
      print(
          f"Неверный формат даты ({e}). Попробуйте еще раз, например:"
          " 2024-05-10"
      )

  