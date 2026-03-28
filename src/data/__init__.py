"""
Staff Scheduling System - Data Module

This module provides data models and utilities for workforce management.
"""

from .workforce import (
    Employee,
    Shift,
    SchedulingConfig,
    generate_synthetic_workforce_data,
    load_workforce_data,
    save_workforce_data,
)

__all__ = [
    "Employee",
    "Shift", 
    "SchedulingConfig",
    "generate_synthetic_workforce_data",
    "load_workforce_data",
    "save_workforce_data",
]
