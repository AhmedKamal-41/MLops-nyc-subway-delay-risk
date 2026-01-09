#!/usr/bin/env python3
import sys
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.monitoring.drift import compute_drift_report

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    # Create data directory if it doesn't exist
    data_dir = Path(__file__).parent.parent / 'data'
    data_dir.mkdir(exist_ok=True)
    
    logger.info("Computing drift report (last 24h vs prior 7d baseline)...")
    report = compute_drift_report()
    
    if not report:
        logger.error("Failed to compute drift report")
        sys.exit(1)
    
    # Save to JSON
    report_path = data_dir / 'drift_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved drift report to {report_path}")
    
    # Print console summary
    print("\n=== Drift Report Summary ===")
    print(f"Baseline Period: {report['baseline_period']['start']} to {report['baseline_period']['end']}")
    print(f"  Rows: {report['baseline_period']['rows']}")
    print(f"Recent Period: {report['recent_period']['start']} to {report['recent_period']['end']}")
    print(f"  Rows: {report['recent_period']['rows']}")
    print("\nFeature Drift (PSI):")
    
    max_psi = 0.0
    significant_features = []
    
    for feature, metrics in report['features'].items():
        psi = metrics['psi']
        interpretation = metrics['interpretation']
        
        # Color coding for interpretation
        if interpretation == "significant_change":
            status = "🔴 SIGNIFICANT"
            significant_features.append(feature)
        elif interpretation == "minor_change":
            status = "🟡 MINOR"
        else:
            status = "🟢 NO CHANGE"
        
        print(f"  {feature:30s} PSI={psi:.4f}  {status}")
        print(f"    Baseline: mean={metrics['baseline_mean']:.2f}, std={metrics['baseline_std']:.2f}")
        print(f"    Recent:   mean={metrics['recent_mean']:.2f}, std={metrics['recent_std']:.2f}")
        
        max_psi = max(max_psi, psi)
    
    print(f"\nMax PSI: {max_psi:.4f}")
    if significant_features:
        print(f"Significant drift detected in: {', '.join(significant_features)}")
        sys.exit(1)
    elif max_psi >= 0.1:
        print("Minor drift detected")
        sys.exit(0)
    else:
        print("No significant drift detected")
        sys.exit(0)


if __name__ == '__main__':
    main()

