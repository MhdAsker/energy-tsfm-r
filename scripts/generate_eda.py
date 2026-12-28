from pathlib import Path

from energy_tsfm_r.visualization.eda import generate_eda

if __name__ == "__main__":
    for path in generate_eda(Path("data/processed/market_panel.parquet"), Path("reports/figures")):
        print(path)
