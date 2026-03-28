"""
Staff Scheduling System - Main Package

A modern, comprehensive staff scheduling optimization system with fairness constraints,
advanced modeling capabilities, and business KPI tracking.

DISCLAIMER: This is an experimental research/education tool. Do not use for
automated decision-making without human review and validation.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "assistant@example.com"
__description__ = "Modern staff scheduling optimization system with fairness constraints"

from .data import Employee, Shift, SchedulingConfig
from .optimization import SchedulingOptimizer
from .eval import SchedulingEvaluator

__all__ = [
    "Employee",
    "Shift",
    "SchedulingConfig", 
    "SchedulingOptimizer",
    "SchedulingEvaluator",
]
