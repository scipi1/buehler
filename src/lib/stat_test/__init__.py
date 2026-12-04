"""Public statistics API; method assumptions are documented on each function."""

from .correlation import pearson
from .distribution import ad_statistic, cvm_statistic, ks_statistic, total_variation, distribution_test
from .multiple_testing import adjust_pvalues
from .resampling import permutation_test
from .screening import distribution_screen, unified_report
from .descriptive import distribution_score, rate_table

__all__ = ['pearson', 'ad_statistic', 'cvm_statistic', 'ks_statistic',
           'total_variation', 'distribution_test', 'adjust_pvalues',
           'permutation_test', 'distribution_screen', 'unified_report',
           'distribution_score', 'rate_table']
