import datetime
import json
import os
import urllib.request
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error
import streamlit as st
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Прогноз геомагнитных бурь (CNN-GRU + Live NOAA)",
    page_icon="🌍",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "geomag_model.pth")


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
    pred = self.fc(out[:, -1, :])
    return pred.view(-1, self.horizon, self.num_targets)


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["bs"] = np.where(df["bz_gsm"] < 0, -df["bz_gsm"], 0.0)
  df["ey"] = -df["plasma_speed"] * df["bz_gsm"] * 1e-3
  df["p_dyn"] = 1.6726e-6 * df["proton_density"] * (df["plasma_speed"] ** 2)
  df["dst_diff1"] = df["dst"].diff(1).fillna(0.0)
  df["bz_diff1"] = df["bz_gsm"].diff(1).fillna(0.0)
  return df


def fetch_noaa_json_fast(url: str) -> pd.DataFrame:
  req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
  with urllib.request.urlopen(req, timeout=15) as resp:
    data = json.loads(resp.read().decode("utf-8"))
  if isinstance(data, list) and len(data) > 1 and isinstance(data[0], list):
    return pd.DataFrame(data[1:], columns=data[0])
  if isinstance(data, list):
    return pd.DataFrame(data[-3000:])
  return pd.DataFrame(data)


@st.cache_data(
    ttl=600, show_spinner="Получение живых данных со спутника DSCOVR (NOAA)..."
)
def load_realtime_noaa() -> pd.DataFrame:
  host = "services.swpc.noaa.gov"
  base = f"https://{host}"

  mag_df = fetch_noaa_json_fast(f"{base}/json/rtsw/rtsw_mag_1m.json")
  if "active" in mag_df.columns:
    mag_df = mag_df[mag_df["active"] == True]
  mag_df["time_tag"] = pd.to_datetime(mag_df["time_tag"])
  for col in ["bx_gsm", "by_gsm", "bz_gsm"]:
    mag_df[col] = pd.to_numeric(mag_df[col], errors="coerce")
  mag_hourly = (
      mag_df.set_index("time_tag")[["bx_gsm", "by_gsm", "bz_gsm"]]
      .resample("1h")
      .mean()
  )

  pls_df = fetch_noaa_json_fast(f"{base}/json/rtsw/rtsw_wind_1m.json")
  if "active" in pls_df.columns:
    pls_df = pls_df[pls_df["active"] == True]
  pls_df["time_tag"] = pd.to_datetime(pls_df["time_tag"])
  pls_df["proton_density"] = pd.to_numeric(
      pls_df["proton_density"], errors="coerce"
  )
  pls_df["plasma_speed"] = pd.to_numeric(
      pls_df["proton_speed"], errors="coerce"
  )
  pls_hourly = (
      pls_df.set_index("time_tag")[["proton_density", "plasma_speed"]]
      .resample("1h")
      .mean()
  )

  live_df = mag_hourly.join(pls_hourly, how="outer").sort_index()

  try:
    dst_df = fetch_noaa_json_fast(f"{base}/products/kyoto-dst.json")
    dst_df["time_tag"] = pd.to_datetime(dst_df["time_tag"])
    dst_df["dst"] = pd.to_numeric(dst_df["dst"], errors="coerce")
    dst_hourly = dst_df.set_index("time_tag")[["dst"]].resample("1h").mean()
    live_df = live_df.join(dst_hourly, how="left")
  except Exception:
    live_df["dst"] = -15.0

  try:
    kp_df = fetch_noaa_json_fast(f"{base}/products/noaa-planetary-k-index.json")
    kp_df["time_tag"] = pd.to_datetime(kp_df["time_tag"])
    kp_df["kp"] = pd.to_numeric(kp_df["Kp"], errors="coerce")
    kp_hourly = kp_df.set_index("time_tag")[["kp"]].resample("1h").ffill()
    live_df = live_df.join(kp_hourly, how="left")
  except Exception:
    live_df["kp"] = 2.0

  live_df = live_df.ffill().bfill()
  bs_temp = np.where(live_df["bz_gsm"] < 0, -live_df["bz_gsm"], 0.0)
  live_df["ae"] = 80.0 + bs_temp * 45.0

  live_df = live_df.tail(24)
  if len(live_df) < 24:
    full_idx = pd.date_range(end=live_df.index.max(), periods=24, freq="1h")
    live_df = live_df.reindex(full_idx).ffill().bfill()

  live_df = add_physics_features(live_df)
  return live_df


@st.cache_data(show_spinner="Загрузка архива NASA OMNI2...")
def load_test_data():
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
  for year in range(2024, 2027):
    try:
      df_y = pd.read_csv(
          base_url.format(year),
          sep=r"\s+",
          header=None,
          usecols=col_indices,
          names=col_names,
      )
      dfs.append(df_y)
    except Exception:
      pass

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
  df = add_physics_features(df)
  return df[df.index >= "2024-01-01"]

@st.cache_resource
def load_trained_model():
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
  checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
  model = GeomagneticForecaster(
      num_features=len(feature_cols), num_targets=3, horizon=6
  )
  model.load_state_dict(checkpoint["model_state_dict"])
  model.to(DEVICE)
  model.eval()
  return model, checkpoint["scaler_x"], checkpoint["scaler_y"], feature_cols


@st.cache_resource(show_spinner="Расчет исторических прогнозов...")
def run_archive_inference(df_test):
  model, scaler_x, scaler_y, feature_cols = load_trained_model()
  target_cols = ["dst", "kp", "ae"]
  seq_len, horizon = 24, 6

  X_scaled = scaler_x.transform(df_test[feature_cols].values)
  Y_scaled = scaler_y.transform(df_test[target_cols].values)
  timestamps = df_test.index

  X_win, Y_win, times = [], [], []
  for i in range(seq_len, len(df_test) - horizon + 1):
    xw = X_scaled[i - seq_len : i]
    yw = Y_scaled[i : i + horizon]
    if not np.isnan(xw).any() and not np.isnan(yw).any():
      X_win.append(xw)
      Y_win.append(yw)
      times.append(timestamps[i - 1])

  X_tensor = torch.tensor(np.array(X_win, dtype=np.float32)).to(DEVICE)
  with torch.no_grad():
    preds_scaled = model(X_tensor).cpu().numpy()

  trues_scaled = np.array(Y_win, dtype=np.float32)
  N = preds_scaled.shape[0]
  preds_inv = scaler_y.inverse_transform(preds_scaled.reshape(-1, 3)).reshape(
      N, horizon, 3
  )
  trues_inv = scaler_y.inverse_transform(trues_scaled.reshape(-1, 3)).reshape(
      N, horizon, 3
  )
  return pd.to_datetime(times), trues_inv, preds_inv


def get_noaa_storm_status(max_kp: float):
  if max_kp < 5.0:
    return (
        "success",
        "🟢 Уровень G0: Спокойная геомагнитная обстановка",
        "Магнитных бурь в ближайшие 6 часов не ожидается. Спутники, связь и"
        " энергосети работают в штатном режиме.",
    )
  elif max_kp < 6.0:
    return (
        "warning",
        "🟡 Уровень G1: Малая магнитная буря",
        "Возможны слабые колебания в электросетях, незначительное влияние на"
        " работу спутников и полярные сияния в высоких широтах.",
    )
  elif max_kp < 7.0:
    return (
        "warning",
        "🟠 Уровень G2: Умеренная магнитная буря",
        "Возможны перепады напряжения в энергосистемах высоких широт и"
        " ухудшение прохождения коротковолновой радиосвязи.",
    )
  elif max_kp < 8.0:
    return (
        "error",
        "🔴 Уровень G3: Сильная магнитная буря",
        "Требуется коррекция напряжения в энергосетях, возможны сбои"
        " спутниковой навигации (GPS/ГЛОНАСС) и радиосвязи.",
    )
  elif max_kp < 9.0:
    return (
        "error",
        "🚨 Уровень G4: Очень сильная магнитная буря",
        "Высокий риск сбоев в работе энергосистем, навигации и космических"
        " аппаратов. Полярные сияния видны в средних широтах.",
    )
  else:
    return (
        "error",
        "☢️ Уровень G5: Экстремальный геомагнитный шторм",
        "Критическая нагрузка на энергосети и орбитальные спутники, возможны"
        " масштабные перебои радиосвязи и навигации.",
    )


st.title("🛰️ Предсказание космической погоды с помощью ИИ")
st.caption(
    "Гибридная нейросетевая модель (1D-CNN + GRU) для прогнозирования"
    " геомагнитных индексов Dst, Kp и AE на 1–6 часов вперёд"
)

if not os.path.exists(MODEL_PATH):
  st.error(
      f"Файл обученной модели не найден: `{MODEL_PATH}`. Сначала запустите"
      " `storm.py`!"
  )
  st.stop()

tab_live, tab_archive = st.tabs(
    ["📡 Реальное время (Прогноз на +6 часов)", "📚 Архив бурь (2024–2026)"]
)

with tab_live:
  col_head, col_btn = st.columns([4, 1])
  with col_head:
    st.subheader(
        "Оперативный прогноз по телеметрии спутника DSCOVR (точка L1)"
    )
  with col_btn:
    if st.button("🔄 Обновить данные", key="btn_refresh_live"):
      load_realtime_noaa.clear()

  try:
    live_df = load_realtime_noaa()
    model, scaler_x, scaler_y, feature_cols = load_trained_model()

    X_live = scaler_x.transform(live_df[feature_cols].values)
    X_tensor = torch.tensor(
        X_live[np.newaxis, :, :], dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():
      pred_scaled = model(X_tensor).cpu().numpy()[0]

    pred_live = scaler_y.inverse_transform(pred_scaled)
    last_time = live_df.index[-1]
    future_times = [last_time + pd.Timedelta(hours=h) for h in range(1, 7)]

    curr_speed = float(live_df["plasma_speed"].iloc[-1])
    curr_bz = float(live_df["bz_gsm"].iloc[-1])
    curr_dens = float(live_df["proton_density"].iloc[-1])
    min_future_dst = float(pred_live[:, 0].min())
    max_future_kp = float(np.clip(pred_live[:, 1], 0, 9).max())

    status_type, status_title, status_desc = get_noaa_storm_status(
        max_future_kp
    )
    if status_type == "success":
      st.success(f"**{status_title}** — {status_desc}")
    elif status_type == "warning":
      st.warning(f"**{status_title}** — {status_desc}")
    else:
      st.error(f"**{status_title}** — {status_desc}")

    st.caption(
        "Последний полученный час телеметрии NOAA:"
        f" **{last_time.strftime('%d.%m.%Y %H:%M')} UTC**"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Скорость ветра", f"{curr_speed:.0f} км/с")
    m2.metric("Поле Bz (GSM)", f"{curr_bz:.1f} нТл")
    m3.metric("Плотность плазмы", f"{curr_dens:.1f} см⁻³")
    m4.metric("Прогноз мин. Dst (6ч)", f"{min_future_dst:.0f} нТл")
    m5.metric("Прогноз макс. Kp (6ч)", f"{max_future_kp:.1f} балла")

    fig_live = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Индекс Dst (нТл) — факт за 24ч и прогноз на +6ч",
            "Планетарный индекс Kp (баллы)",
            "Индекс AE (нТл) — авроральная активность",
        ),
    )

    target_cols = ["dst", "kp", "ae"]
    for idx, col_name in enumerate(target_cols):
      row_num = idx + 1
      show_leg = idx == 0

      fig_live.add_trace(
          go.Scatter(
              x=live_df.index,
              y=live_df[col_name],
              name="Факт за 24 часа (NOAA)",
              line=dict(color="#FFFFFF", width=2.5),
              legendgroup="fact",
              showlegend=show_leg,
          ),
          row=row_num,
          col=1,
      )

      forecast_x = [last_time] + future_times
      forecast_y = [live_df[col_name].iloc[-1]] + list(pred_live[:, idx])

      fig_live.add_trace(
          go.Scatter(
              x=forecast_x,
              y=forecast_y,
              name="Прогноз нейросети (+1..+6 ч.)",
              mode="lines+markers",
              line=dict(color="#ff4b4b", width=2.8, dash="dash"),
              marker=dict(size=7, color="#ff4b4b"),
              legendgroup="pred",
              showlegend=show_leg,
          ),
          row=row_num,
          col=1,
      )

    fig_live.update_layout(
        height=760,
        hovermode="x unified",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1
        ),
        margin=dict(l=40, r=20, t=50, b=30),
    )
    fig_live.update_yaxes(title_text="Dst (нТл)", row=1, col=1)
    fig_live.update_yaxes(title_text="Kp (баллы)", row=2, col=1)
    fig_live.update_yaxes(title_text="AE (нТл)", row=3, col=1)
    st.plotly_chart(fig_live, use_container_width=True, key="plot_live_chart")

    st.subheader("📋 Почасовой прогноз на ближайшие 6 часов (UTC)")
    forecast_table = pd.DataFrame({
        "Время (UTC)": [t.strftime("%d.%m.%Y %H:%M") for t in future_times],
        "Горизонт": [f"+{h} ч." for h in range(1, 7)],
        "Прогноз Dst (нТл)": np.round(pred_live[:, 0], 1),
        "Прогноз Kp (баллы)": np.round(np.clip(pred_live[:, 1], 0, 9), 1),
        "Прогноз AE (нТл)": np.round(np.maximum(pred_live[:, 2], 0), 0),
    })
    st.dataframe(forecast_table, use_container_width=True, hide_index=True)

  except Exception as e:
    st.error(f"Не удалось загрузить оперативные данные NOAA SWPC: {e}")

with tab_archive:
  load_arch = st.checkbox(
      "📂 Загрузить исторический архив бурь NASA (2024–2026)",
      value=False,
      key="chk_load_arch",
  )

  if not load_arch:
    st.info(
        "Поставьте галочку выше, чтобы загрузить архивные данные NASA OMNI2 и"
        " проанализировать работу модели на прошлых бурях."
    )
  else:
    df_test = load_test_data()
    window_times, trues_inv, preds_inv = run_archive_inference(df_test)

    st.sidebar.header("⚙️ Настройки архива")
    presets = {
        "Свой период (выбрать в календаре)": None,
        "Супербуря 10-13 мая 2024 (G5)": (
            datetime.date(2024, 5, 10),
            datetime.date(2024, 5, 13),
        ),
        "Мощная буря 10-12 октября 2024 (G4)": (
            datetime.date(2024, 10, 9),
            datetime.date(2024, 10, 12),
        ),
        "Октябрьская буря 10-16 октября 2026": (
            datetime.date(2026, 10, 10),
            datetime.date(2026, 10, 16),
        ),
    }
    selected_preset = st.sidebar.selectbox(
        "Быстрый переход к буре:", list(presets.keys()), key="sel_preset"
    )

    min_date = window_times.min().date()
    max_date = window_times.max().date()

    if presets[selected_preset] is not None:
      default_start, default_end = presets[selected_preset]
    else:
      default_start = datetime.date(2024, 5, 10)
      default_end = datetime.date(2024, 5, 13)

    date_range = st.sidebar.date_input(
        "Выберите интервал дат:",
        value=(default_start, default_end),
        min_value=min_date,
        max_value=max_date,
        key="date_range_arch",
    )

    st.sidebar.markdown("---")
    show_h1 = st.sidebar.checkbox("Прогноз +1 час", value=True, key="chk_h1")
    show_h3 = st.sidebar.checkbox("Прогноз +3 часа", value=True, key="chk_h3")
    show_h6 = st.sidebar.checkbox("Прогноз +6 часов", value=True, key="chk_h6")

    if len(date_range) != 2:
      st.info("👈 Выберите конечную дату в календаре слева.")
    else:
      start_dt = pd.Timestamp(date_range[0])
      end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
      mask = (window_times >= start_dt) & (window_times <= end_dt)

      if mask.sum() == 0:
        st.warning("За выбранный период нет данных в архиве.")
      else:
        t_sub = window_times[mask]
        true_sub = trues_inv[mask]
        pred_sub = preds_inv[mask]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Минимум Dst", f"{float(true_sub[:, 0, 0].min()):.0f} нТл")
        col2.metric(
            "Максимум Kp", f"{float(true_sub[:, 0, 1].max()):.1f} балла"
        )
        col3.metric("Максимум AE", f"{float(true_sub[:, 0, 2].max()):.0f} нТл")
        col4.metric(
            "Ошибка Dst (+1 ч)",
            f"{root_mean_squared_error(true_sub[:, 0, 0], pred_sub[:, 0, 0]):.1f} нТл",
        )

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=(
                "Индекс Dst (нТл)",
                "Планетарный индекс Kp (баллы)",
                "Индекс AE (нТл)",
            ),
        )

        for idx in range(3):
          row_num = idx + 1
          show_leg = idx == 0

          fig.add_trace(
              go.Scatter(
                  x=t_sub + pd.Timedelta(hours=1),
                  y=true_sub[:, 0, idx],
                  name="Реальные данные (OMNI)",
                  line=dict(color="#FFFFFF", width=2.5),
                  legendgroup="real",
                  showlegend=show_leg,
              ),
              row=row_num,
              col=1,
          )
          if show_h1:
            fig.add_trace(
                go.Scatter(
                    x=t_sub + pd.Timedelta(hours=1),
                    y=pred_sub[:, 0, idx],
                    name="Прогноз +1 час",
                    line=dict(color="#3399ff", width=1.8, dash="dash"),
                    legendgroup="h1",
                    showlegend=show_leg,
                ),
                row=row_num,
                col=1,
            )
          if show_h3:
            fig.add_trace(
                go.Scatter(
                    x=t_sub + pd.Timedelta(hours=3),
                    y=pred_sub[:, 2, idx],
                    name="Прогноз +3 часа",
                    line=dict(color="#ff9933", width=1.8, dash="dashdot"),
                    legendgroup="h3",
                    showlegend=show_leg,
                ),
                row=row_num,
                col=1,
            )
          if show_h6:
            fig.add_trace(
                go.Scatter(
                    x=t_sub + pd.Timedelta(hours=6),
                    y=pred_sub[:, 5, idx],
                    name="Прогноз +6 часов",
                    line=dict(color="#ff4b4b", width=2.0, dash="dot"),
                    legendgroup="h6",
                    showlegend=show_leg,
                ),
                row=row_num,
                col=1,
            )

        fig.update_layout(
            height=800,
            hovermode="x unified",
            legend=dict(
                orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1
            ),
            margin=dict(l=40, r=20, t=50, b=30),
        )
        st.plotly_chart(fig, use_container_width=True, key="plot_archive_chart")
