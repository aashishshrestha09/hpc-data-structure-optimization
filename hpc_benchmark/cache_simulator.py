"""
Cache Performance Simulator
This module simulates cache behavior to demonstrate the impact of data locality
optimizations in HPC applications.
"""

from typing import Dict, List, Set
import numpy as np
from dataclasses import dataclass
from enum import Enum


class AccessPattern(Enum):
    """Enumeration of different memory access patterns."""

    ROW_MAJOR = "row_major"
    COLUMN_MAJOR = "column_major"
    BLOCKED = "blocked"
    RANDOM = "random"


@dataclass
class CacheConfig:
    """Configuration for cache simulation."""

    cache_size: int = 32768  # 32KB L1 cache
    line_size: int = 64  # 64-byte cache lines
    associativity: int = 8  # 8-way set associative

    @property
    def num_sets(self) -> int:
        """Calculate number of cache sets."""
        return self.cache_size // (self.line_size * self.associativity)


@dataclass
class CacheStats:
    """Statistics for cache performance."""

    total_accesses: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cold_misses: int = 0
    conflict_misses: int = 0

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        return self.cache_hits / self.total_accesses if self.total_accesses > 0 else 0.0

    @property
    def miss_rate(self) -> float:
        """Calculate cache miss rate."""
        return (
            self.cache_misses / self.total_accesses if self.total_accesses > 0 else 0.0
        )


class CacheSimulator:
    """
    Simple cache simulator to demonstrate the impact of data locality.
    Simulates a set-associative cache with LRU replacement policy.
    """

    def __init__(self, config: CacheConfig):
        """
        Initialize cache simulator.

        Args:
            config (CacheConfig): Cache configuration
        """
        self.config = config
        self.cache_sets: List[List[int]] = [[] for _ in range(config.num_sets)]
        self.stats = CacheStats()
        self.accessed_lines: Set[int] = set()

    def reset(self) -> None:
        """Reset cache state and statistics."""
        self.cache_sets = [[] for _ in range(self.config.num_sets)]
        self.stats = CacheStats()
        self.accessed_lines.clear()

    def _get_cache_line(self, address: int) -> int:
        """Get cache line number for given address."""
        return address // self.config.line_size

    def _get_set_index(self, cache_line: int) -> int:
        """Get cache set index for given cache line."""
        return cache_line % self.config.num_sets

    def _get_tag(self, cache_line: int) -> int:
        """Get cache tag for given cache line."""
        return cache_line // self.config.num_sets

    def access_memory(self, address: int) -> bool:
        """
        Simulate memory access and return whether it's a cache hit.

        Args:
            address (int): Memory address being accessed

        Returns:
            bool: True if cache hit, False if cache miss
        """
        self.stats.total_accesses += 1

        cache_line = self._get_cache_line(address)
        set_index = self._get_set_index(cache_line)
        tag = self._get_tag(cache_line)

        cache_set = self.cache_sets[set_index]

        # Check for cache hit
        if tag in cache_set:
            # Move to end (most recently used)
            cache_set.remove(tag)
            cache_set.append(tag)
            self.stats.cache_hits += 1
            return True

        # Cache miss
        self.stats.cache_misses += 1

        # Determine miss type
        if cache_line not in self.accessed_lines:
            self.stats.cold_misses += 1
            self.accessed_lines.add(cache_line)
        else:
            self.stats.conflict_misses += 1

        # Add to cache
        if len(cache_set) >= self.config.associativity:
            # Remove least recently used
            cache_set.pop(0)

        cache_set.append(tag)
        return False

    def simulate_matrix_access(
        self, rows: int, cols: int, pattern: AccessPattern, block_size: int = 64
    ) -> CacheStats:
        """
        Simulate matrix access patterns.

        Args:
            rows (int): Number of matrix rows
            cols (int): Number of matrix columns
            pattern (AccessPattern): Access pattern to simulate
            block_size (int): Block size for blocked access

        Returns:
            CacheStats: Cache performance statistics
        """
        self.reset()

        # Assume each matrix element is 8 bytes (double precision)
        element_size = 8
        base_address = 0

        if pattern == AccessPattern.ROW_MAJOR:
            # Access matrix in row-major order (good spatial locality)
            for i in range(rows):
                for j in range(cols):
                    address = base_address + (i * cols + j) * element_size
                    self.access_memory(address)

        elif pattern == AccessPattern.COLUMN_MAJOR:
            # Access matrix in column-major order (poor spatial locality)
            for j in range(cols):
                for i in range(rows):
                    address = base_address + (i * cols + j) * element_size
                    self.access_memory(address)

        elif pattern == AccessPattern.BLOCKED:
            # Access matrix in blocked pattern (optimized for cache)
            for i0 in range(0, rows, block_size):
                for j0 in range(0, cols, block_size):
                    # Process block
                    for i in range(i0, min(i0 + block_size, rows)):
                        for j in range(j0, min(j0 + block_size, cols)):
                            address = base_address + (i * cols + j) * element_size
                            self.access_memory(address)

        elif pattern == AccessPattern.RANDOM:
            # Random access pattern (worst case for cache)
            np.random.seed(42)  # For reproducible results
            indices = np.random.permutation(rows * cols)
            for idx in indices:
                i, j = divmod(idx, cols)
                address = base_address + (i * cols + j) * element_size
                self.access_memory(address)

        return self.stats


class DataLocalityAnalyzer:
    """
    Analyzer for demonstrating data locality impacts in HPC applications.
    """

    def __init__(self):
        """Initialize the data locality analyzer."""
        self.cache_config = CacheConfig()
        self.simulator = CacheSimulator(self.cache_config)

    def compare_access_patterns(self, matrix_size: int) -> Dict[str, CacheStats]:
        """
        Compare different matrix access patterns.

        Args:
            matrix_size (int): Size of square matrix to analyze

        Returns:
            Dict[str, CacheStats]: Cache statistics for each access pattern
        """
        results = {}

        patterns = [
            AccessPattern.ROW_MAJOR,
            AccessPattern.COLUMN_MAJOR,
            AccessPattern.BLOCKED,
            AccessPattern.RANDOM,
        ]

        for pattern in patterns:
            stats = self.simulator.simulate_matrix_access(
                matrix_size, matrix_size, pattern, block_size=64
            )
            results[pattern.value] = stats

        return results

    def analyze_block_size_impact(
        self, matrix_size: int, block_sizes: List[int]
    ) -> Dict[int, CacheStats]:
        """
        Analyze the impact of different block sizes on cache performance.

        Args:
            matrix_size (int): Size of square matrix
            block_sizes (List[int]): List of block sizes to test

        Returns:
            Dict[int, CacheStats]: Cache statistics for each block size
        """
        results = {}

        for block_size in block_sizes:
            stats = self.simulator.simulate_matrix_access(
                matrix_size, matrix_size, AccessPattern.BLOCKED, block_size
            )
            results[block_size] = stats

        return results

    def generate_locality_report(self, pattern_results: Dict[str, CacheStats]) -> str:
        """
        Generate a detailed report on data locality analysis.

        Args:
            pattern_results (Dict[str, CacheStats]): Results from pattern comparison

        Returns:
            str: Formatted analysis report
        """
        report = []
        report.append("DATA LOCALITY ANALYSIS REPORT")
        report.append("=" * 50)

        report.append("\nCache Configuration:")
        report.append(f"  Cache Size: {self.cache_config.cache_size} bytes")
        report.append(f"  Line Size: {self.cache_config.line_size} bytes")
        report.append(f"  Associativity: {self.cache_config.associativity}-way")
        report.append(f"  Number of Sets: {self.cache_config.num_sets}")

        report.append("\nAccess Pattern Comparison:")
        report.append(
            f"{'Pattern':<15} {'Hit Rate':<10} {'Miss Rate':<10} {'Cold Misses':<12} {'Conflict Misses':<15}"
        )
        report.append("-" * 70)

        for pattern_name, stats in pattern_results.items():
            report.append(
                f"{pattern_name:<15} {stats.hit_rate:<10.3f} {stats.miss_rate:<10.3f} "
                f"{stats.cold_misses:<12} {stats.conflict_misses:<15}"
            )

        # Calculate relative performance
        row_major_stats = pattern_results.get("row_major")
        if row_major_stats:
            report.append("\nRelative Performance (vs Row-Major):")
            for pattern_name, stats in pattern_results.items():
                if pattern_name != "row_major":
                    miss_ratio = stats.cache_misses / row_major_stats.cache_misses
                    report.append(f"  {pattern_name}: {miss_ratio:.2f}x cache misses")

        # Key insights
        report.append("\nKey Insights:")
        report.append(
            "1. Row-major access provides best spatial locality for row-major matrices"
        )
        report.append(
            "2. Column-major access causes significant cache misses due to poor spatial locality"
        )
        report.append(
            "3. Blocked access optimizes temporal locality by reusing cache lines"
        )
        report.append(
            "4. Random access represents worst-case scenario for cache performance"
        )

        # Recommendations
        report.append("\nOptimization Recommendations:")
        report.append(
            "1. Use blocked algorithms for large matrices to improve temporal locality"
        )
        report.append(
            "2. Ensure data structures match access patterns (row-major vs column-major)"
        )
        report.append("3. Consider cache line size when designing algorithms")
        report.append("4. Implement prefetching for predictable access patterns")
        report.append("5. Use loop tiling to fit working sets in cache")

        return "\n".join(report)


def demonstrate_cache_optimization():
    """
    Demonstrate cache optimization techniques with concrete examples.
    """
    print("Cache Optimization Demonstration")
    print("=" * 40)

    analyzer = DataLocalityAnalyzer()

    # Test with different matrix sizes
    matrix_sizes = [256, 512, 1024]

    for size in matrix_sizes:
        print(f"\nAnalyzing {size}x{size} matrix:")

        # Compare access patterns
        pattern_results = analyzer.compare_access_patterns(size)

        # Display results
        print(f"{'Pattern':<15} {'Hit Rate':<10} {'Cache Misses':<12}")
        print("-" * 40)
        for pattern, stats in pattern_results.items():
            print(f"{pattern:<15} {stats.hit_rate:<10.3f} {stats.cache_misses:<12}")

        # Show improvement
        row_major_misses = pattern_results["row_major"].cache_misses
        column_major_misses = pattern_results["column_major"].cache_misses
        blocked_misses = pattern_results["blocked"].cache_misses

        print("\nOptimization Impact:")
        print(
            f"  Blocked vs Column-major: {column_major_misses/blocked_misses:.1f}x fewer misses"
        )
        print(
            f"  Row-major vs Column-major: {column_major_misses/row_major_misses:.1f}x fewer misses"
        )

    # Generate detailed report
    final_results = analyzer.compare_access_patterns(512)
    report = analyzer.generate_locality_report(final_results)
    print(f"\n{report}")


if __name__ == "__main__":
    demonstrate_cache_optimization()
