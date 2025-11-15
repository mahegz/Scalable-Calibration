import pandas as pd
import ast
import numpy as np
import argparse
import os


def format_value_std(mean, std):
    """Format mean and std as 'mean ± std' with 3 significant figures"""
    # Round to 3 significant figures
    mean_rounded = float(f"{mean:.3g}")
    std_rounded = float(f"{std:.3g}")
    return f"{mean_rounded:.3g} ± {std_rounded:.3g}"


def safe_eval_dict(s):
    """Safely evaluate a dictionary string, handling both single and double quotes"""
    s = s.replace("'", '"')
    return ast.literal_eval(s)


def process_calibration_results(input_file):
    # Read the CSV file
    df = pd.read_csv(input_file)

    # Strip whitespace from method column
    df["method"] = df["method"].astype(str).str.strip()

    # Parse the dictionary strings into actual dictionaries
    df["mean_dict"] = df["mean"].apply(safe_eval_dict)
    df["std_dict"] = df["std"].apply(safe_eval_dict)

    # Get all unique metrics from the dictionaries
    all_metrics = set()
    for d in df["mean_dict"]:
        all_metrics.update(d.keys())
    all_metrics = sorted(list(all_metrics))

    # Create new DataFrame with metrics as columns and method as index
    result_df = pd.DataFrame(index=df["method"], columns=all_metrics)

    # Fill in the values
    for i, row in df.iterrows():
        for metric in all_metrics:
            mean = row["mean_dict"].get(metric, np.nan)
            std = row["std_dict"].get(metric, np.nan)
            if not (np.isnan(mean) or np.isnan(std)):
                result_df.at[row["method"], metric] = format_value_std(mean, std)
            else:
                result_df.at[row["method"], metric] = ""

    return result_df


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="Process calibration results CSV into a readable format"
    )
    parser.add_argument("input_file", help="Path to the input CSV file")
    parser.add_argument(
        "--output",
        "-o",
        help="Path for the output CSV file (default: input_file_formatted.csv)",
    )
    args = parser.parse_args()

    # Validate input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' does not exist")
        return

    # Process the results
    result_df = process_calibration_results(args.input_file)

    # Determine output file path
    if args.output:
        output_file = args.output
    else:
        # Create output filename based on input filename
        input_dir = os.path.dirname(args.input_file)
        input_basename = os.path.basename(args.input_file)
        name, ext = os.path.splitext(input_basename)
        output_file = os.path.join(input_dir, f"{name}_formatted{ext}")

    # Save to CSV
    result_df.to_csv(output_file)
    print(f"\nResults saved to: {output_file}")

    # Also print to console for immediate viewing
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print("\nFormatted Calibration Results:")
    print(result_df)


if __name__ == "__main__":
    main()
