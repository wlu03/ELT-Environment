"""Source formats and size bounds shared by submission and offline replay."""

DBT_SUFFIXES = frozenset({".sql", ".yml", ".yaml"})
PROJECT_SUFFIXES = DBT_SUFFIXES | {".tf"}
MAX_PROJECT_FILES = 512
MAX_PROJECT_BYTES = 4 * 1024 * 1024
