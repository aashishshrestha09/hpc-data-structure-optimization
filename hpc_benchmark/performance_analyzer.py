"""
Performance Analysis and Comparison Tool
This module provides comprehensive performance analysis and visualization
for comparing naive vs optimized matrix operations.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional
import psutil
import os
import sys
from dataclasses import dataclass, asdict
import json
import pandas as pd
import time
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Set seaborn style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9


@dataclass
class BenchmarkResult:
    """Data class to store benchmark results."""

    matrix_size: int
    operation: str
    implementation: str
    execution_time: float
    speedup: float = 1.0
    memory_usage: float = 0.0
    cache_efficiency: float = 0.0


@dataclass
class SystemInfo:
    """System information for benchmarking context."""

    cpu_count: int
    cpu_freq: float
    memory_total_gb: float
    python_version: str
    numpy_version: str
    platform: str


class PerformanceAnalyzer:
    """
    Enterprise-grade performance analysis tool for matrix operations.
    Provides comprehensive comparison between naive and optimized implementations.
    """

    def __init__(self, output_dir: str = "results"):
        """Initialize the performance analyzer."""
        self.results: List[BenchmarkResult] = []
        self.system_info = self._collect_system_info()
        self.output_dir = output_dir
        self._ensure_output_directory()

    def _ensure_output_directory(self) -> None:
        """Create output directory if it doesn't exist."""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def _collect_system_info(self) -> SystemInfo:
        """Collect comprehensive system information."""
        try:
            cpu_freq = psutil.cpu_freq()
            freq = cpu_freq.current if cpu_freq else 0.0
        except:
            freq = 0.0

        return SystemInfo(
            cpu_count=psutil.cpu_count(),
            cpu_freq=freq,
            memory_total_gb=psutil.virtual_memory().total / (1024**3),
            python_version=sys.version.split()[0],
            numpy_version=np.__version__,
            platform=os.name,
        )

    def run_comprehensive_benchmark(self, sizes: List[int]) -> pd.DataFrame:
        """
        Execute comprehensive performance benchmarks across matrix sizes.

        Args:
            sizes: List of matrix sizes to benchmark

        Returns:
            DataFrame containing all benchmark results
        """
        print("🚀 Starting Comprehensive HPC Performance Analysis")
        print("=" * 60)
        print(
            f"System: {self.system_info.cpu_count} cores, "
            f"{self.system_info.memory_total_gb:.1f}GB RAM"
        )
        print("=" * 60)

        for size in sizes:
            print(f"\n📊 Benchmarking {size}×{size} matrices...")

            try:
                # Benchmark naive implementations
                naive_results = self._benchmark_naive_operations(size)

                # Benchmark optimized implementations
                optimized_results = self._benchmark_optimized_operations(size)

                # Store results
                self.results.extend(naive_results + optimized_results)

                # Display progress
                self._display_size_results(size, naive_results, optimized_results)

            except Exception as e:
                print(f"❌ Error benchmarking size {size}: {e}")
                continue

        return self._create_results_dataframe()

    def _benchmark_naive_operations(self, size: int) -> List[BenchmarkResult]:
        """Benchmark naive matrix operations."""
        from naive_matrix_ops import NaiveMatrixOperations

        naive = NaiveMatrixOperations()
        results = []

        try:
            # Create matrices
            A = naive.create_matrix(size, size)
            B = naive.create_matrix(size, size)

            # Multiplication
            start = time.perf_counter()
            naive.matrix_multiply_naive(A, B)
            mult_time = time.perf_counter() - start

            # Transpose
            start = time.perf_counter()
            naive.transpose_naive(A)
            trans_time = time.perf_counter() - start

            # Sum
            start = time.perf_counter()
            naive.sum_matrix_elements(A)
            sum_time = time.perf_counter() - start

            results = [
                BenchmarkResult(size, "multiplication", "naive", mult_time),
                BenchmarkResult(size, "transpose", "naive", trans_time),
                BenchmarkResult(size, "sum", "naive", sum_time),
            ]

        except Exception as e:
            print(f"⚠️  Naive benchmark failed for size {size}: {e}")

        return results

    def _benchmark_optimized_operations(self, size: int) -> List[BenchmarkResult]:
        """Benchmark optimized matrix operations."""
        from optimized_matrix_ops import OptimizedMatrixOperations

        opt = OptimizedMatrixOperations(block_size=64)
        results = []

        try:
            # Create matrices
            A = opt.create_matrix_numpy(size, size)
            B = opt.create_matrix_numpy(size, size)

            # Blocked multiplication
            start = time.perf_counter()
            opt.matrix_multiply_blocked(A, B)
            blocked_time = time.perf_counter() - start

            # I-K-J multiplication
            start = time.perf_counter()
            opt.matrix_multiply_ikj_order(A, B)
            ikj_time = time.perf_counter() - start

            # Blocked transpose
            start = time.perf_counter()
            opt.transpose_blocked(A)
            trans_time = time.perf_counter() - start

            # Optimized sum
            start = time.perf_counter()
            opt.sum_matrix_elements_optimized(A)
            sum_time = time.perf_counter() - start

            results = [
                BenchmarkResult(size, "multiplication", "blocked", blocked_time),
                BenchmarkResult(size, "multiplication", "ikj_reordered", ikj_time),
                BenchmarkResult(size, "transpose", "blocked", trans_time),
                BenchmarkResult(size, "sum", "optimized", sum_time),
            ]

        except Exception as e:
            print(f"⚠️  Optimized benchmark failed for size {size}: {e}")

        return results

    def _display_size_results(
        self,
        size: int,
        naive_results: List[BenchmarkResult],
        opt_results: List[BenchmarkResult],
    ) -> None:
        """Display results for a specific matrix size."""
        if not naive_results or not opt_results:
            return

        print(
            f"   {'Operation':<15} {'Naive (s)':<10} {'Optimized (s)':<12} {'Speedup':<8}"
        )
        print("   " + "-" * 50)

        # Find corresponding operations
        naive_mult = next(
            (r for r in naive_results if r.operation == "multiplication"), None
        )
        opt_mult = next(
            (r for r in opt_results if r.operation == "multiplication"), None
        )

        if naive_mult and opt_mult:
            speedup = naive_mult.execution_time / opt_mult.execution_time
            print(
                f"   {'Multiplication':<15} {naive_mult.execution_time:<10.4f} "
                f"{opt_mult.execution_time:<12.4f} {speedup:<8.2f}x"
            )

    def _create_results_dataframe(self) -> pd.DataFrame:
        """Create structured DataFrame from results."""
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame([asdict(r) for r in self.results])

        # Calculate speedups
        for size in df["matrix_size"].unique():
            for operation in df["operation"].unique():
                size_op_data = df[
                    (df["matrix_size"] == size) & (df["operation"] == operation)
                ]

                naive_data = size_op_data[size_op_data["implementation"] == "naive"]
                if not naive_data.empty:
                    naive_time = naive_data["execution_time"].iloc[0]

                    for idx, row in size_op_data.iterrows():
                        if row["implementation"] != "naive":
                            speedup = naive_time / row["execution_time"]
                            df.at[idx, "speedup"] = speedup

        return df

    def create_comprehensive_visualizations(self, df: pd.DataFrame) -> str:
        """Create industry-standard performance visualizations."""
        if df.empty:
            print("⚠️  No data available for visualization")
            return ""

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], width_ratios=[1, 1])

        # Define color palette
        colors = sns.color_palette("husl", n_colors=8)

        # 1. Execution Time Comparison
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_execution_times(df, ax1, colors)

        # 2. Speedup Analysis
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_speedup_analysis(df, ax2, colors)

        # 3. Performance Heatmap
        ax3 = fig.add_subplot(gs[1, :])
        self._plot_performance_heatmap(df, ax3)

        # 4. Scalability Analysis
        ax4 = fig.add_subplot(gs[2, 0])
        self._plot_scalability(df, ax4, colors)

        # 5. Implementation Comparison
        ax5 = fig.add_subplot(gs[2, 1])
        self._plot_implementation_comparison(df, ax5, colors)

        plt.suptitle(
            "HPC Data Locality Optimization Performance Analysis",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(self.output_dir, "hpc_performance_comprehensive.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"📊 Comprehensive visualizations saved to: {plot_path}")
        return plot_path

    def _plot_execution_times(self, df: pd.DataFrame, ax, colors) -> None:
        """Plot execution time comparison."""
        mult_data = df[df["operation"] == "multiplication"]

        for i, impl in enumerate(mult_data["implementation"].unique()):
            impl_data = mult_data[mult_data["implementation"] == impl]
            if not impl_data.empty:
                ax.plot(
                    impl_data["matrix_size"],
                    impl_data["execution_time"],
                    marker="o",
                    linewidth=2.5,
                    markersize=6,
                    label=impl.replace("_", " ").title(),
                    color=colors[i],
                )

        ax.set_xlabel("Matrix Size (N×N)", fontweight="bold")
        ax.set_ylabel("Execution Time (seconds)", fontweight="bold")
        ax.set_title("Matrix Multiplication Performance", fontweight="bold", pad=20)
        ax.legend(frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")

    def _plot_speedup_analysis(self, df: pd.DataFrame, ax, colors) -> None:
        """Plot speedup analysis."""
        speedup_data = df[(df["speedup"] > 1) & (df["operation"] == "multiplication")]

        if speedup_data.empty:
            ax.text(
                0.5,
                0.5,
                "No speedup data available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return

        pivot_data = speedup_data.pivot(
            index="matrix_size", columns="implementation", values="speedup"
        )

        pivot_data.plot(kind="bar", ax=ax, color=colors[2:], alpha=0.8, width=0.7)
        ax.set_xlabel("Matrix Size", fontweight="bold")
        ax.set_ylabel("Speedup Factor", fontweight="bold")
        ax.set_title("Performance Speedup Analysis", fontweight="bold", pad=20)
        ax.legend(title="Implementation", frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    def _plot_performance_heatmap(self, df: pd.DataFrame, ax) -> None:
        """Create performance heatmap."""
        # Create pivot table for heatmap
        heatmap_data = df.pivot_table(
            index="implementation",
            columns="matrix_size",
            values="execution_time",
            aggfunc="mean",
        )

        if heatmap_data.empty:
            ax.text(
                0.5,
                0.5,
                "Insufficient data for heatmap",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return

        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".4f",
            cmap="YlOrRd",
            ax=ax,
            cbar_kws={"label": "Execution Time (s)"},
        )
        ax.set_title(
            "Performance Heatmap by Implementation and Matrix Size",
            fontweight="bold",
            pad=20,
        )
        ax.set_xlabel("Matrix Size", fontweight="bold")
        ax.set_ylabel("Implementation", fontweight="bold")

    def _plot_scalability(self, df: pd.DataFrame, ax, colors) -> None:
        """Plot scalability analysis."""
        mult_data = df[df["operation"] == "multiplication"]

        # Calculate complexity trends
        for i, impl in enumerate(mult_data["implementation"].unique()):
            impl_data = mult_data[mult_data["implementation"] == impl]
            if len(impl_data) > 1:
                # Fit polynomial to show scaling behavior
                sizes = impl_data["matrix_size"].values
                times = impl_data["execution_time"].values

                # Calculate empirical complexity
                if len(sizes) >= 2:
                    complexity = np.polyfit(np.log(sizes), np.log(times), 1)[0]
                    ax.plot(
                        sizes,
                        times,
                        "o-",
                        label=f"{impl} (O(n^{complexity:.1f}))",
                        color=colors[i],
                        linewidth=2,
                    )

        ax.set_xlabel("Matrix Size", fontweight="bold")
        ax.set_ylabel("Execution Time (seconds)", fontweight="bold")
        ax.set_title("Algorithmic Scalability Analysis", fontweight="bold", pad=20)
        ax.legend(frameon=True, fancybox=True, shadow=True)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    def _plot_implementation_comparison(self, df: pd.DataFrame, ax, colors) -> None:
        """Plot implementation comparison."""
        # Get largest matrix size for comparison
        largest_size = df["matrix_size"].max()
        size_data = df[df["matrix_size"] == largest_size]

        if size_data.empty:
            return

        # Group by operation and implementation
        comparison = size_data.groupby(["operation", "implementation"])[
            "execution_time"
        ].mean()

        comparison.plot(kind="bar", ax=ax, color=colors, alpha=0.8)
        ax.set_xlabel("Operation & Implementation", fontweight="bold")
        ax.set_ylabel("Execution Time (seconds)", fontweight="bold")
        ax.set_title(
            f"Implementation Comparison ({largest_size}×{largest_size})",
            fontweight="bold",
            pad=20,
        )
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    def generate_executive_summary(self, df: pd.DataFrame) -> str:
        """Generate executive summary report."""
        if df.empty:
            return "No benchmark data available for report generation."

        summary = []
        summary.append("=" * 80)
        summary.append("HPC DATA LOCALITY OPTIMIZATION - EXECUTIVE SUMMARY")
        summary.append("=" * 80)

        # System Information
        summary.append("\n🖥️  SYSTEM CONFIGURATION:")
        summary.append(f"   CPU Cores: {self.system_info.cpu_count}")
        summary.append(f"   CPU Frequency: {self.system_info.cpu_freq:.0f} MHz")
        summary.append(f"   Memory: {self.system_info.memory_total_gb:.1f} GB")
        summary.append(f"   Python: {self.system_info.python_version}")
        summary.append(f"   NumPy: {self.system_info.numpy_version}")

        # Performance Summary
        speedup_data = df[df["speedup"] > 1]
        if not speedup_data.empty:
            max_speedup = speedup_data["speedup"].max()
            avg_speedup = speedup_data["speedup"].mean()

            summary.append("\n📈 PERFORMANCE IMPROVEMENTS:")
            summary.append(f"   Maximum Speedup: {max_speedup:.2f}x")
            summary.append(f"   Average Speedup: {avg_speedup:.2f}x")

            # Best performing implementations
            summary.append("\n🏆 TOP PERFORMING IMPLEMENTATIONS:")
            top_performers = speedup_data.nlargest(3, "speedup")
            for idx, row in top_performers.iterrows():
                summary.append(
                    f"   {row['implementation']} ({row['operation']}): "
                    f"{row['speedup']:.2f}x @ {row['matrix_size']}×{row['matrix_size']}"
                )

        # Key Insights
        summary.append("\n💡 KEY INSIGHTS:")
        summary.append(
            "   • Cache-friendly algorithms provide significant performance gains"
        )
        summary.append("   • Memory layout optimization is critical for large matrices")
        summary.append("   • Loop reordering (i-k-j) improves spatial locality")
        summary.append("   • Blocked algorithms optimize temporal locality")

        # Recommendations
        summary.append("\n🎯 RECOMMENDATIONS:")
        summary.append(
            "   1. Implement blocked matrix multiplication for matrices > 256×256"
        )
        summary.append(
            "   2. Use contiguous memory layouts (NumPy arrays vs nested lists)"
        )
        summary.append("   3. Apply i-k-j loop ordering for better cache utilization")
        summary.append("   4. Profile memory access patterns before optimization")
        summary.append("   5. Consider cache hierarchy in algorithm design")

        summary.append("\n" + "=" * 80)

        return "\n".join(summary)

    def export_results(
        self, df: pd.DataFrame, filename: str = "benchmark_results"
    ) -> None:
        """Export results in multiple formats."""
        base_path = os.path.join(self.output_dir, filename)

        # Export as JSON
        results_dict = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "system_info": asdict(self.system_info),
                "total_benchmarks": len(df),
            },
            "results": df.to_dict("records"),
            "summary_statistics": {
                "matrix_sizes": df["matrix_size"].unique().tolist(),
                "operations": df["operation"].unique().tolist(),
                "implementations": df["implementation"].unique().tolist(),
                "max_speedup": df["speedup"].max() if not df.empty else 0,
                "avg_execution_time": (
                    df["execution_time"].mean() if not df.empty else 0
                ),
            },
        }

        json_path = f"{base_path}.json"
        with open(json_path, "w") as f:
            json.dump(results_dict, f, indent=2, default=str)

        # Export as CSV
        csv_path = f"{base_path}.csv"
        df.to_csv(csv_path, index=False)

        print("📁 Results exported:")
        print(f"   JSON: {json_path}")
        print(f"   CSV: {csv_path}")


def run_enterprise_benchmark(sizes: Optional[List[int]] = None) -> tuple:
    """
    Run enterprise-grade performance benchmark.

    Args:
        sizes: List of matrix sizes to benchmark

    Returns:
        Tuple of (results_dataframe, analyzer_instance)
    """
    if sizes is None:
        sizes = [64, 128, 256, 512]  # Conservative sizes for reliability

    print("🚀 Initializing Enterprise HPC Performance Benchmark")
    print(f"📋 Testing matrix sizes: {sizes}")

    analyzer = PerformanceAnalyzer()

    try:
        # Run comprehensive benchmarks
        results_df = analyzer.run_comprehensive_benchmark(sizes)

        if results_df.empty:
            print("❌ No benchmark results obtained")
            return results_df, analyzer

        # Generate visualizations
        plot_path = analyzer.create_comprehensive_visualizations(results_df)

        # Generate and display summary
        summary = analyzer.generate_executive_summary(results_df)
        print(f"\n{summary}")

        # Export results
        analyzer.export_results(results_df)

        print("\n✅ Benchmark completed successfully!")
        print(f"📊 Visualizations: {plot_path}")
        print(f"📁 Results exported to: {analyzer.output_dir}/")

        return results_df, analyzer

    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback

        traceback.print_exc()
        return pd.DataFrame(), analyzer


if __name__ == "__main__":
    results, analyzer = run_enterprise_benchmark([100, 200, 400])
