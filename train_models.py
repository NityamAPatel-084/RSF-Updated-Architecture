"""Train and save Gradient Boosting & Random Forest models into `models/`."""

from utils.forecasting import train_and_save_all


def main() -> None:
    print("=" * 70)
    print("RETAIL SALES FORECASTING - MODEL TRAINING & PERSISTENCE")
    print("=" * 70)

    metadata = train_and_save_all()

    ds = metadata["data_summary"]
    sp = metadata["split"]
    print(f"\nData: {ds['total_orders']:,} orders ({ds['date_start']} to {ds['date_end']})")
    print(
        f"Chronological Split: Train={sp['train_rows']:,} | "
        f"Val={sp['val_rows']:,} | Test={sp['test_rows']:,}"
    )

    print("\nOrder-Level Models (saved to models/):")
    for key in ["gradient_boosting", "random_forest"]:
        info = metadata["order_models"][key]
        m = info["metrics"]
        print(
            f"  {info['label']:18s} | "
            f"Train R2={m['train']['r2']:.4f} | "
            f"Val R2={m['val']['r2']:.4f} | "
            f"Test R2={m['test']['r2']:.4f} | "
            f"Test RMSE=${m['test']['rmse']:,.2f} | "
            f"Test MAE=${m['test']['mae']:,.2f}"
        )

    mf = metadata["monthly_forecasting"]
    he = mf["holdout_evaluation"]
    print(
        f"\nMonthly Revenue Forecasting ({mf['complete_months']} complete months, "
        f"{he['holdout_months']}-month recursive backtest):"
    )
    for key in ["gradient_boosting", "random_forest", "ensemble"]:
        m = he[key]
        print(
            f"  {key:18s} | "
            f"R2={m['r2']:.4f} | RMSE=${m['rmse']:,.2f} | MAE=${m['mae']:,.2f}"
        )

    print(f"\nWinner (Order-Level Test R2): {metadata['order_models'][metadata['winner_order_model']]['label']}")
    print("Saved artifacts:")
    print("  - models/gradient_boosting.pkl")
    print("  - models/random_forest.pkl")
    print("  - models/model_metadata.json")
    print("  - models/other_models/monthly_gradient_boosting.pkl")
    print("  - models/other_models/monthly_random_forest.pkl")
    print("  - models/other_models/monthly_trend_ridge.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
