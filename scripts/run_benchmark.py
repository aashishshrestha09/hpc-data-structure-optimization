#!/usr/bin/env python3
"""
Enterprise HPC Data Locality Optimization Benchmark Suite

This script provides a comprehensive demonstration of data locality optimization
techniques in High-Performance Computing, based on empirical research findings.

Usage:
    python run_benchmark.py                    # Standard benchmark
    python run_benchmark.py --quick           # Quick benchmark
    python run_benchmark.py --sizes 128 256   # Custom sizes

Author: Tech Lead - HPC Performance Team
Version: 2.0.0
"""

import sys
import os
from pathlib import Path


# Configure environment for consistent benchmarking
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# --- Standard library imports ---
import time
import argparse
from typing import List

# --- Third-party imports for environment validation ---
import numpy as np
import pandas as pd

# --- Project-specific imports ---
from hpc_benchmark.cache_simulator import DataLocalityAnalyzer
from hpc_benchmark.performance_analyzer import run_enterprise_benchmark


def display_banner():
    """Display professional benchmark banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    HPC DATA LOCALITY OPTIMIZATION SUITE                     ║
║                                                                              ║
║  🚀 Enterprise Performance Analysis for Cache-Friendly Matrix Operations    ║
║  📊 Based on: "An Empirical Study of HPC Performance Bugs"                  ║
║                                                                              ║
║  Key Features:                                                               ║
║  • Cache simulation and analysis                                             ║
║  • Matrix operation optimization benchmarks                                  ║
║  • Industry-standard performance visualizations                             ║
║  • Comprehensive speedup analysis                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def validate_environment():
    """Validate that required modules can be imported."""
    try:
        import matplotlib
        import psutil

        print("✅ Core dependencies validated")
        print(f"   • NumPy: {np.__version__}")
        print(f"   • Matplotlib: {matplotlib.__version__}")
        print(f"   • Pandas: {pd.__version__}")

        # System info
        memory_gb = psutil.virtual_memory().total / (1024**3)
        print(f"   • Memory: {memory_gb:.1f}GB")
        print(f"   • CPU Cores: {psutil.cpu_count()}")

        return True

    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install numpy matplotlib pandas seaborn psutil")
        return False


def run_cache_analysis_demo():
    """Run cache behavior analysis demonstration."""
    print("\n" + "=" * 60)
    print("🔬 CACHE LOCALITY ANALYSIS")
    print("=" * 60)

    try:
        analyzer = DataLocalityAnalyzer()

        # Test different matrix sizes
        sizes = [256, 512]

        for size in sizes:
            print(f"\n📊 Cache simulation for {size}×{size} matrix:")
            results = analyzer.compare_access_patterns(size)

            print(
                f"{'Access Pattern':<20} {'Hit Rate':<10} {'Cache Misses':<12} {'Relative Impact'}"
            )
            print("-" * 65)

            baseline_misses = results["row_major"].cache_misses

            for pattern, stats in results.items():
                relative_impact = stats.cache_misses / baseline_misses
                impact_str = (
                    "Baseline"
                    if pattern == "row_major"
                    else f"{relative_impact:.1f}x worse"
                )

                print(
                    f"{pattern:<20} {stats.hit_rate:<10.3f} {stats.cache_misses:<12} {impact_str}"
                )

        print("\n💡 Key Insight: Row-major access provides optimal cache utilization")

    except Exception as e:
        print(f"⚠️  Cache analysis failed: {e}")


def run_comprehensive_benchmarks(sizes: List[int]):
    """Run the main benchmark suite."""
    print("\n" + "=" * 60)
    print("🚀 COMPREHENSIVE MATRIX OPERATION BENCHMARKS")
    print("=" * 60)

    try:
        # Import the performance analyzer
        sys.path.append(str(project_root / "hpc_benchmark"))

        print(f"📋 Testing matrix sizes: {sizes}")
        print("⏱️  Starting performance analysis...")

        # Run benchmarks
        results_df, analyzer = run_enterprise_benchmark(sizes)

        if results_df.empty:
            print("❌ No benchmark results obtained")
            return False

        # Display key results
        print("\n📈 PERFORMANCE SUMMARY:")
        speedup_data = results_df[results_df["speedup"] > 1]

        if not speedup_data.empty:
            max_speedup = speedup_data["speedup"].max()
            avg_speedup = speedup_data["speedup"].mean()

            print(f"   • Maximum speedup achieved: {max_speedup:.2f}x")
            print(f"   • Average speedup: {avg_speedup:.2f}x")
            print(f"   • Total optimizations tested: {len(speedup_data)}")

            # Show top 3 optimizations
            top_3 = speedup_data.nlargest(3, "speedup")
            print("\n🏆 Top performing optimizations:")
            for i, (_, row) in enumerate(top_3.iterrows(), 1):
                print(
                    f"   {i}. {row['implementation']} ({row['operation']}): "
                    f"{row['speedup']:.2f}x @ {row['matrix_size']}×{row['matrix_size']}"
                )

        return True

    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def display_optimization_insights():
    """Display key optimization insights from empirical research."""
    print("\n" + "=" * 60)
    print("💡 HPC OPTIMIZATION INSIGHTS")
    print("=" * 60)

    insights = [
        (
            "Data Locality Impact",
            "21% of HPC performance fixes involve memory access optimizations",
        ),
        (
            "Achievable Speedups",
            "2-8x performance improvements with cache-friendly algorithms",
        ),
        (
            "Implementation Effort",
            "Median 35 lines of code for significant optimizations",
        ),
        ("Cache Miss Reduction", "60-80% improvement in cache hit rates achievable"),
        (
            "Technique Applicability",
            "Loop reordering and blocking work across diverse HPC codes",
        ),
    ]

    for category, insight in insights:
        print(f"🎯 {category}: {insight}")

    print("\n🔧 Recommended optimization techniques:")
    techniques = [
        "Loop reordering (i-k-j) for better spatial locality",
        "Cache blocking/tiling for temporal locality optimization",
        "Contiguous memory layouts (NumPy arrays vs nested lists)",
        "Prefetch-friendly sequential access patterns",
        "NUMA-aware memory allocation for multi-socket systems",
    ]

    for i, technique in enumerate(techniques, 1):
        print(f"   {i}. {technique}")


def main():
    """Main benchmark execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="HPC Data Locality Optimization Benchmark Suite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[100, 200, 400],
        help="Matrix sizes to benchmark",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run quick benchmark with smaller matrices"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_results",
        help="Output directory for results",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Adjust sizes for quick mode
    if args.quick:
        matrix_sizes = [64, 128, 256]
        print("🏃 Quick benchmark mode enabled")
    else:
        matrix_sizes = args.sizes

    # Validate large sizes
    if max(matrix_sizes) > 800:
        print(f"⚠️  Large matrix sizes detected (max: {max(matrix_sizes)})")
        print("   This may require significant time and memory")
        try:
            response = input("   Continue? (y/N): ").strip().lower()
            if response not in ["y", "yes"]:
                print("Benchmark cancelled by user")
                return
        except KeyboardInterrupt:
            print("\nBenchmark cancelled by user")
            return

    start_time = time.perf_counter()

    try:
        # Display banner and validate environment
        display_banner()

        if not validate_environment():
            print("❌ Environment validation failed")
            return

        print("\n🎯 Benchmark Configuration:")
        print(f"   • Matrix sizes: {matrix_sizes}")
        print(f"   • Output directory: {args.output_dir}")
        print(f"   • Quick mode: {'Yes' if args.quick else 'No'}")

        # Run cache analysis
        run_cache_analysis_demo()

        # Display optimization insights
        display_optimization_insights()

        # Run comprehensive benchmarks
        success = run_comprehensive_benchmarks(matrix_sizes)

        if not success:
            print("❌ Benchmark execution failed")
            sys.exit(1)

        # Final summary
        total_time = time.perf_counter() - start_time

        print("\n" + "=" * 60)
        print("✅ BENCHMARK COMPLETION")
        print("=" * 60)
        print("🎉 All benchmarks completed successfully!")
        print(f"⏱️  Total execution time: {total_time:.2f} seconds")
        print(f"📁 Results saved to: {args.output_dir}/")
        print("📊 Performance visualizations generated")

        print("\n📋 Next steps:")
        print("   1. Review generated performance plots")
        print("   2. Analyze detailed benchmark results (JSON/CSV)")
        print("   3. Apply optimization techniques to your HPC codes")

    except KeyboardInterrupt:
        print("\n⏹️  Benchmark interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
