from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.download import download_from_config


def load_data() -> tuple[pd.DataFrame, object]:
    """Carrega o CSV existente ou baixa os dados caso ele não exista."""

    config = load_config()

    raw_path = (
        config.raw_dir
        / f"{config.symbol}_{config.start_date}_{config.end_date}.csv"
    )

    if raw_path.exists():
        print(f"Carregando dados existentes: {raw_path}")

        df = pd.read_csv(
            raw_path,
            parse_dates=["Date"],
            index_col="Date",
        )
    else:
        print("CSV não encontrado. Baixando dados do Yahoo Finance...")
        df = download_from_config(config)

    df = df.sort_index()

    return df, config


def create_summary(
    close: pd.Series,
    daily_returns: pd.Series,
    symbol: str,
) -> dict:
    """Cria um resumo estatístico dos dados."""

    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])

    absolute_change = last_close - first_close
    percentage_change = (absolute_change / first_close) * 100

    best_day = daily_returns.idxmax()
    worst_day = daily_returns.idxmin()

    return {
        "symbol": symbol,
        "period_start": str(close.index.min().date()),
        "period_end": str(close.index.max().date()),
        "observations": int(len(close)),
        "closing_price": {
            "initial": first_close,
            "final": last_close,
            "minimum": float(close.min()),
            "maximum": float(close.max()),
            "mean": float(close.mean()),
            "median": float(close.median()),
            "standard_deviation": float(close.std()),
            "absolute_change": float(absolute_change),
            "percentage_change": float(percentage_change),
        },
        "daily_returns_percent": {
            "mean": float(daily_returns.mean()),
            "median": float(daily_returns.median()),
            "standard_deviation": float(daily_returns.std()),
            "minimum": float(daily_returns.min()),
            "maximum": float(daily_returns.max()),
            "best_day": str(best_day.date()),
            "worst_day": str(worst_day.date()),
        },
    }


def save_close_history(
    close: pd.Series,
    symbol: str,
    output_path: Path,
) -> None:
    """Gera o gráfico histórico do preço de fechamento."""

    plt.figure(figsize=(12, 6))
    plt.plot(close.index, close.values)

    plt.title(f"Histórico do preço de fechamento ajustado — {symbol}")
    plt.xlabel("Data")
    plt.ylabel("Preço de fechamento")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def save_moving_averages(
    close: pd.Series,
    symbol: str,
    output_path: Path,
) -> None:
    """Gera o gráfico com médias móveis de 20 e 60 pregões."""

    moving_average_20 = close.rolling(window=20).mean()
    moving_average_60 = close.rolling(window=60).mean()

    plt.figure(figsize=(12, 6))

    plt.plot(
        close.index,
        close.values,
        label="Fechamento",
        alpha=0.7,
    )

    plt.plot(
        moving_average_20.index,
        moving_average_20.values,
        label="Média móvel de 20 pregões",
    )

    plt.plot(
        moving_average_60.index,
        moving_average_60.values,
        label="Média móvel de 60 pregões",
    )

    plt.title(f"Preço de fechamento e médias móveis — {symbol}")
    plt.xlabel("Data")
    plt.ylabel("Preço")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def save_returns_distribution(
    daily_returns: pd.Series,
    symbol: str,
    output_path: Path,
) -> None:
    """Gera o histograma dos retornos percentuais diários."""

    plt.figure(figsize=(10, 6))
    plt.hist(daily_returns.values, bins=50)

    plt.axvline(
        daily_returns.mean(),
        linestyle="--",
        label=f"Média: {daily_returns.mean():.3f}%",
    )

    plt.title(f"Distribuição dos retornos diários — {symbol}")
    plt.xlabel("Retorno diário (%)")
    plt.ylabel("Frequência")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    df, config = load_data()

    if "Close" not in df.columns:
        raise ValueError("A coluna Close não foi encontrada.")

    close = df["Close"].astype(float).dropna()

    if close.empty:
        raise ValueError("Não existem preços de fechamento válidos.")

    # Variação percentual entre cada pregão e o pregão anterior.
    daily_returns = close.pct_change().dropna() * 100

    config.reports_dir.mkdir(parents=True, exist_ok=True)

    summary = create_summary(
        close=close,
        daily_returns=daily_returns,
        symbol=config.symbol,
    )

    summary_path = config.reports_dir / "eda_summary.json"
    history_path = config.reports_dir / "eda_close_history.png"
    averages_path = config.reports_dir / "eda_moving_averages.png"
    returns_path = config.reports_dir / "eda_daily_returns.png"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    save_close_history(
        close,
        config.symbol,
        history_path,
    )

    save_moving_averages(
        close,
        config.symbol,
        averages_path,
    )

    save_returns_distribution(
        daily_returns,
        config.symbol,
        returns_path,
    )

    price = summary["closing_price"]
    returns = summary["daily_returns_percent"]

    print("\nANÁLISE EXPLORATÓRIA")
    print(f"Ticker:                  {summary['symbol']}")
    print(
        f"Período:                 "
        f"{summary['period_start']} até {summary['period_end']}"
    )
    print(f"Quantidade de registros: {summary['observations']}")

    print("\nPREÇO DE FECHAMENTO")
    print(f"Preço inicial:            {price['initial']:.2f}")
    print(f"Preço final:              {price['final']:.2f}")
    print(f"Menor preço:              {price['minimum']:.2f}")
    print(f"Maior preço:              {price['maximum']:.2f}")
    print(f"Média:                    {price['mean']:.2f}")
    print(f"Mediana:                  {price['median']:.2f}")
    print(f"Desvio-padrão:            {price['standard_deviation']:.2f}")
    print(f"Variação absoluta:        {price['absolute_change']:.2f}")
    print(f"Variação percentual:      {price['percentage_change']:.2f}%")

    print("\nRETORNOS DIÁRIOS")
    print(f"Retorno médio:            {returns['mean']:.4f}%")
    print(f"Desvio-padrão:            {returns['standard_deviation']:.4f}%")
    print(
        f"Maior alta:               "
        f"{returns['maximum']:.2f}% em {returns['best_day']}"
    )
    print(
        f"Maior queda:              "
        f"{returns['minimum']:.2f}% em {returns['worst_day']}"
    )

    print("\nArquivos gerados:")
    print(f"  {summary_path}")
    print(f"  {history_path}")
    print(f"  {averages_path}")
    print(f"  {returns_path}")

    print("\nANÁLISE EXPLORATÓRIA CONCLUÍDA COM SUCESSO!")


if __name__ == "__main__":
    main()