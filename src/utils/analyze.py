import os
import sys
import json
import argparse
import statistics
from typing import Dict, Any

def calculate_calibration(scores):
    """
    Calculates the 1st and 99th percentiles of raw scores to 
    suggest optimal leveling bounds for the backend.
    """
    if not scores:
        return 0.0, 1.0, 0.5, 6.0
        
    import numpy as np
    
    # Use percentiles to find the 'Active Range' (excluding outliers)
    low_bound = float(np.percentile(scores, 1))
    high_bound = float(np.percentile(scores, 99))
    
    # Suggest a stable mid (0.5) and stretch (default 6.0)
    return round(low_bound, 4), round(high_bound, 4), 0.5, 6.0

def generate_visual_report(data: Dict[str, Any], output_image: str):
    """Generates a multi-panel Matplotlib report."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Warning] Matplotlib not found. Skipping graphical report.")
        return

    if not data:
        print("No data to plot.")
        return

    first_item = next(iter(data.values()))
    # Extract metrics
    has_processed = all('score' in d for d in data.values())
    
    if has_processed:
        overall_scores = [d['score'] for d in data.values()]
        tech_scores = [d['liqe_score'] for d in data.values()]
        topiq_scores = [d['topiq_iaa'] for d in data.values()]
        star_ratings = [d['rating'] for d in data.values()]
    else:
        # If we only have raw scores
        overall_scores = [(d.get('raw_liqe', 0) + d.get('raw_topiq_iaa', 0)) / 2 for d in data.values()]
        tech_scores = [d.get('raw_liqe', 0) for d in data.values()]
        topiq_scores = [d.get('raw_topiq_iaa', 0) for d in data.values()]
        star_ratings = [0] * len(data)

    total_images = len(data)
    mean_overall = sum(overall_scores) / total_images

    fig, axes = plt.subplots(3, 3, figsize=(22, 18))
    fig.suptitle(f"AI Quality Assessment Analysis - Model Sensitivity", fontsize=22, fontweight='bold')

    # Calculate raw overall for comparison
    raw_liqe = [d.get('raw_liqe', 0) for d in data.values()]
    raw_topiq_iaa = [d.get('raw_topiq_iaa', 0) for d in data.values()]
    raw_overall = [(l + t) / 2 for l, t in zip(raw_liqe, raw_topiq_iaa)]
    
    # helper to get index from calib_XXX.jpg
    def get_idx(fn):
        digits = ''.join(filter(str.isdigit, fn))
        return int(digits) if digits else 0

    is_calib_set = any('calib' in fn.lower() for fn in data.keys())
    indices = [get_idx(fn) for fn in data.keys()]
    if is_calib_set and len(set(indices)) == len(indices) and len(indices) > 1:
        sorted_pairs = sorted(zip(indices, overall_scores))
        s_idx, s_scores = zip(*sorted_pairs)
    else:
        s_idx = list(range(1, len(overall_scores) + 1))
        s_scores = overall_scores

    # 1. RAW Overall Score Histogram
    axes[0, 0].hist(raw_overall, bins=15, color='#95a5a6', edgecolor='black', alpha=0.7)
    axes[0, 0].set_title("RAW Score Distribution (Uncalibrated)", fontsize=14)
    axes[0, 0].set_xlabel("Raw Score (0.0 - 1.0)")
    mean_raw = (sum(raw_overall) / len(raw_overall)) if raw_overall else 0.0
    axes[0, 0].axvline(mean_raw, color='red', linestyle='dashed')

    # 2. ADJUSTED Overall Score Histogram
    axes[0, 1].hist(overall_scores, bins=15, color='#3498db', edgecolor='black', alpha=0.7)
    axes[0, 1].set_title("ADJUSTED Score Distribution (Calibrated)", fontsize=14)
    axes[0, 1].set_xlabel("Final Score (0.0 - 1.0)")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].axvline(mean_overall, color='red', linestyle='dashed', label=f'Mean: {mean_overall:.2f}')
    axes[0, 1].legend()

    # 3. Star Rating Bar Chart
    if has_processed:
        labels = [f"{i}★" for i in range(1, 6)]
        counts = [star_ratings.count(i) for i in range(1, 6)]
        colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60']
        axes[0, 2].bar(labels, counts, color=colors, edgecolor='black', alpha=0.8)
        axes[0, 2].set_title("Final Star Rating Counts", fontsize=14)
        axes[0, 2].set_ylabel("Number of Photos")
    else:
        axes[0, 2].text(0.5, 0.5, "Stars Not Applicable", ha='center', va='center')

    # 4. Tech vs Aesthetic Scatter Plot (Adjusted)
    axes[1, 0].scatter(tech_scores, topiq_scores, c=overall_scores, cmap='viridis', alpha=0.6, edgecolors='w')
    axes[1, 0].set_title("Adjusted Tech vs Aesthetic Balance", fontsize=14)
    axes[1, 0].set_xlabel("LIQE (Adjusted)")
    axes[1, 0].set_ylabel("TOPIQ (Adjusted)")
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(0, 1)
    
    # 5. Calibration Curve (Raw -> Adjusted)
    if 'raw_liqe' in first_item:
        axes[1, 1].scatter(raw_liqe, tech_scores, alpha=0.5, label='LIQE', color='#3498db')
        axes[1, 1].scatter(raw_topiq_iaa, topiq_scores, alpha=0.3, label='TOPIQ', color='#e67e22')
        axes[1, 1].set_title("Calibration Curve (Transfer Function)", fontsize=14)
        axes[1, 1].set_xlabel("Raw Input (0-1)")
        axes[1, 1].set_ylabel("Adjusted Output (0-1)")
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, "Raw data missing", ha='center', va='center')

    # 6. SENSITIVITY TEST: Score vs File Index
    axes[1, 2].plot(s_idx, s_scores, marker='o', linestyle='-', color='#d35400', alpha=0.6)
    axes[1, 2].set_title("Sensitivity Test (Score vs Index)" if is_calib_set else "Score Progression", fontsize=14)
    axes[1, 2].set_xlabel("Image Index (Increasing Degradation)" if is_calib_set else "Image Index")
    axes[1, 2].set_ylabel("Final Adjusted Score (0-1)")
    axes[1, 2].set_ylim(0, 1)
    if is_calib_set:
        # Add spans to show the degradation zones for calibration sets
        axes[1, 2].axvspan(0, 50, color='green', alpha=0.1, label='Clean')
        axes[1, 2].axvspan(50, 70, color='orange', alpha=0.1, label='Noisy')
        axes[1, 2].axvspan(70, 90, color='red', alpha=0.1, label='Blurry')
        axes[1, 2].axvspan(90, 100, color='black', alpha=0.1, label='Artifacts')
        axes[1, 2].legend()

    # 7. Boxplot of Metric Distributions (Adjusted)
    axes[2, 0].boxplot([overall_scores, tech_scores, topiq_scores], tick_labels=['Overall', 'LIQE', 'TOPIQ'], patch_artist=True)
    axes[2, 0].set_title("Metric Variance (Adjusted)", fontsize=14)
    axes[2, 0].set_ylabel("Score Range")
    axes[2, 0].set_ylim(0, 1)

    # Clear unused slots
    axes[2, 1].axis('off')
    axes[2, 2].axis('off')

    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_image, dpi=150)
    print(f"\n[Success] Visual analysis report saved to: {output_image}")

def print_terminal_report(data):
    total = len(data)
    if total == 0: return

    keys = next(iter(data.values())).keys()
    
    print("\n" + "="*60)
    print(f"       AutoRate SUMMARY")
    print("="*60)
    print(f" Total Images: {total}")
    
    if 'score' in keys:
        avg_score = (sum(d['score'] for d in data.values()) / total) * 10
        print(f" Average Score: {avg_score:.2f} / 10")
        
        stars = [d['rating'] for d in data.values()]
        print("-" * 60)
        print(" Star Distribution:")
        for i in range(1, 6):
            count = stars.count(i)
            bar = "#" * int((count / total) * 40) if total > 0 else ""
            print(f"  {i} Stars: {count:3d} | {bar}")
    else:
        avg_liqe = sum(d['raw_liqe'] for d in data.values()) / total
        avg_topiq_iaa = sum(d['raw_topiq_iaa'] for d in data.values()) / total
        print(f" Avg Raw LIQE:      {avg_liqe:.4f}")
        print(f" Avg Raw TOPIQ_IAA: {avg_topiq_iaa:.4f}")
    
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="AI Rater Analysis & Calibration Tool")
    parser.add_argument("json_file", help="JSON result file from dt_rater_backend.py")
    parser.add_argument("--output", default="analysis_report.png", help="Path to save report image")
    args = parser.parse_args()

    if not os.path.exists(args.json_file):
        print(f"Error: File {args.json_file} not found.")
        return

    with open(args.json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not data:
        print("Error: JSON file is empty.")
        return

    # Check for raw scores to provide calibration suggestions
    first_item = next(iter(data.values()))
    if "raw_liqe" in first_item and "raw_topiq_iaa" in first_item:
        print("\n--- LEVELING CALIBRATION ANALYSIS ---")
        raw_liqe = [v["raw_liqe"] for v in data.values() if "raw_liqe" in v]
        raw_topiq_iaa = [v["raw_topiq_iaa"] for v in data.values() if "raw_topiq_iaa" in v]
        
        l_low, l_high, l_mid, l_stretch = calculate_calibration(raw_liqe)
        t_low, t_high, t_mid, t_stretch = calculate_calibration(raw_topiq_iaa)
        
        print(f"Suggested LIQE:      Min={l_low}, Max={l_high}, Mid={l_mid}, Stretch={l_stretch}")
        print(f"Suggested TOPIQ_IAA: Min={t_low}, Max={t_high}, Mid={t_mid}, Stretch={t_stretch}")
        print("--------------------------------------")

    print_terminal_report(data)
    generate_visual_report(data, args.output)

if __name__ == "__main__":
    main()
