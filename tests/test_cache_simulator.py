import unittest
from hpc_benchmark.cache_simulator import (
    CacheSimulator,
    CacheConfig,
    AccessPattern,
    DataLocalityAnalyzer,
    CacheStats,
)


class TestCacheSimulator(unittest.TestCase):
    def setUp(self):
        self.config = CacheConfig(cache_size=1024, line_size=64, associativity=2)
        self.sim = CacheSimulator(self.config)

    def test_cache_line_and_set_index(self):
        address = 128
        cache_line = self.sim._get_cache_line(address)
        set_index = self.sim._get_set_index(cache_line)
        tag = self.sim._get_tag(cache_line)

        # 128 // 64 = 2 cache line
        self.assertEqual(cache_line, 2)
        # num_sets = 1024 // (64 * 2) = 8 sets, 2 % 8 = 2
        self.assertEqual(set_index, 2)
        # tag = 2 // 8 = 0
        self.assertEqual(tag, 0)

    def test_cache_hit_and_miss(self):
        # Access an address twice -> first miss (cold), second hit
        address = 0
        self.assertFalse(self.sim.access_memory(address))  # Miss
        self.assertTrue(self.sim.access_memory(address))  # Hit

        stats = self.sim.stats
        self.assertEqual(stats.total_accesses, 2)
        self.assertEqual(stats.cache_hits, 1)
        self.assertEqual(stats.cache_misses, 1)
        self.assertEqual(stats.cold_misses, 1)
        self.assertEqual(stats.conflict_misses, 0)

    def test_lru_replacement_policy(self):
        # Fill a cache set to associativity limit and ensure LRU eviction
        # Create addresses mapping to same set but different tags
        addresses = [0, 64 * 8, 64 * 16]  # Same set_index but different tags
        # First two should fill the cache set (associativity=2)
        self.assertFalse(self.sim.access_memory(addresses[0]))  # Miss
        self.assertFalse(self.sim.access_memory(addresses[1]))  # Miss
        stats = self.sim.stats
        self.assertEqual(stats.cache_misses, 2)

        # Third access should evict the least recently used (addresses[0])
        self.assertFalse(self.sim.access_memory(addresses[2]))  # Miss due to eviction
        stats = self.sim.stats
        self.assertEqual(stats.cache_misses, 3)

        # Now accessing addresses[0] again should cause a miss again (evicted)
        self.assertFalse(self.sim.access_memory(addresses[0]))  # Miss
        stats = self.sim.stats
        self.assertEqual(stats.cache_misses, 4)

    def test_simulate_matrix_access_patterns(self):
        # Basic test for each access pattern returns CacheStats with >0 accesses
        for pattern in AccessPattern:
            stats = self.sim.simulate_matrix_access(
                rows=8, cols=8, pattern=pattern, block_size=4
            )
            self.assertIsInstance(stats, CacheStats)
            self.assertGreater(stats.total_accesses, 0)
            self.assertEqual(
                stats.total_accesses, 8 * 8
            )  # One access per matrix element expected

    def test_data_locality_analyzer_compare_access_patterns(self):
        analyzer = DataLocalityAnalyzer()
        results = analyzer.compare_access_patterns(matrix_size=16)

        self.assertIsInstance(results, dict)
        self.assertIn("row_major", results)
        self.assertIn("column_major", results)
        self.assertIn("blocked", results)
        self.assertIn("random", results)

        for stats in results.values():
            self.assertIsInstance(stats, CacheStats)
            self.assertEqual(stats.total_accesses, 16 * 16)

    def test_generate_locality_report_contains_expected_sections(self):
        analyzer = DataLocalityAnalyzer()
        results = analyzer.compare_access_patterns(16)
        report = analyzer.generate_locality_report(results)

        self.assertIn("DATA LOCALITY ANALYSIS REPORT", report)
        self.assertIn("Cache Configuration:", report)
        self.assertIn("Access Pattern Comparison:", report)
        self.assertIn("Key Insights:", report)
        self.assertIn("Optimization Recommendations:", report)


if __name__ == "__main__":
    unittest.main()
