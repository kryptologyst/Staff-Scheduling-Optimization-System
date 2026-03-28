"""
Staff Scheduling System - Modern Optimization Framework

This module provides a comprehensive staff scheduling optimization system with
fairness constraints, advanced modeling capabilities, and business KPI tracking.

DISCLAIMER: This is an experimental research/education tool. Do not use for
automated decision-making without human review and validation.
"""

import logging
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


class Employee(BaseModel):
    """Employee data model with validation."""
    
    employee_id: str = Field(..., description="Unique employee identifier")
    name: str = Field(..., description="Employee name (anonymized)")
    skills: List[str] = Field(default_factory=list, description="Employee skills")
    hourly_wage: float = Field(..., ge=0, description="Hourly wage rate")
    max_hours_per_week: float = Field(default=40.0, ge=0, le=80, description="Maximum weekly hours")
    min_hours_per_week: float = Field(default=0.0, ge=0, description="Minimum weekly hours")
    availability: Dict[str, List[int]] = Field(
        default_factory=dict, 
        description="Availability by day of week (0-6) and hour slots (0-23)"
    )
    preferences: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Employee preferences and constraints"
    )


class Shift(BaseModel):
    """Shift data model with validation."""
    
    shift_id: str = Field(..., description="Unique shift identifier")
    name: str = Field(..., description="Shift name")
    start_time: int = Field(..., ge=0, le=23, description="Start hour (0-23)")
    end_time: int = Field(..., ge=0, le=23, description="End hour (0-23)")
    required_skills: List[str] = Field(default_factory=list, description="Required skills")
    min_employees: int = Field(default=1, ge=1, description="Minimum employees needed")
    max_employees: int = Field(default=1, ge=1, description="Maximum employees allowed")
    priority: float = Field(default=1.0, ge=0, description="Shift priority weight")


class SchedulingConfig(BaseModel):
    """Configuration for scheduling optimization."""
    
    # Optimization parameters
    objective_type: str = Field(default="minimize_cost", description="Objective: minimize_cost, maximize_coverage, balance_workload")
    fairness_weight: float = Field(default=0.1, ge=0, le=1, description="Weight for fairness in objective")
    max_solve_time: int = Field(default=300, ge=1, description="Maximum solve time in seconds")
    
    # Constraints
    max_consecutive_hours: int = Field(default=8, ge=1, description="Maximum consecutive working hours")
    min_rest_hours: int = Field(default=8, ge=1, description="Minimum rest hours between shifts")
    max_shifts_per_week: int = Field(default=5, ge=1, description="Maximum shifts per employee per week")
    
    # Business constraints
    service_level_target: float = Field(default=0.95, ge=0, le=1, description="Target service level")
    overtime_cost_multiplier: float = Field(default=1.5, ge=1, description="Overtime cost multiplier")


def generate_synthetic_workforce_data(
    n_employees: int = 10,
    n_shifts: int = 14,
    seed: int = RANDOM_SEED
) -> Tuple[List[Employee], List[Shift]]:
    """
    Generate synthetic workforce data for testing and demonstration.
    
    Args:
        n_employees: Number of employees to generate
        n_shifts: Number of shifts to generate
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (employees, shifts) lists
    """
    np.random.seed(seed)
    
    # Generate employees
    employees = []
    skills_pool = ["cashier", "manager", "stock", "customer_service", "security"]
    
    for i in range(n_employees):
        # Generate availability (simplified: available 6 days, random hours)
        availability = {}
        for day in range(6):  # Monday to Saturday
            available_hours = sorted(np.random.choice(24, size=np.random.randint(4, 12), replace=False))
            availability[str(day)] = available_hours
        
        employee = Employee(
            employee_id=f"EMP_{i+1:03d}",
            name=f"Employee_{i+1}",
            skills=np.random.choice(skills_pool, size=np.random.randint(1, 4), replace=False).tolist(),
            hourly_wage=round(np.random.uniform(12.0, 25.0), 2),
            max_hours_per_week=np.random.choice([20, 30, 40]),
            min_hours_per_week=np.random.choice([0, 10, 15]),
            availability=availability,
            preferences={
                "preferred_shifts": np.random.choice(["morning", "afternoon", "evening"], size=2, replace=False).tolist(),
                "unavailable_days": np.random.choice(range(7), size=np.random.randint(0, 2), replace=False).tolist()
            }
        )
        employees.append(employee)
    
    # Generate shifts
    shifts = []
    shift_templates = [
        ("Morning", 6, 14, ["cashier", "manager"]),
        ("Afternoon", 14, 22, ["cashier", "customer_service"]),
        ("Evening", 18, 2, ["cashier", "security"]),
        ("Night", 22, 6, ["security", "stock"]),
        ("Weekend_Morning", 8, 16, ["cashier", "manager"]),
        ("Weekend_Evening", 16, 23, ["cashier", "customer_service"]),
    ]
    
    for i in range(n_shifts):
        template = shift_templates[i % len(shift_templates)]
        shift = Shift(
            shift_id=f"SHIFT_{i+1:03d}",
            name=f"{template[0]}_{i+1}",
            start_time=template[1],
            end_time=template[2],
            required_skills=template[3],
            min_employees=1,
            max_employees=np.random.randint(2, 5),
            priority=np.random.uniform(0.5, 1.5)
        )
        shifts.append(shift)
    
    return employees, shifts


def save_workforce_data(
    employees: List[Employee], 
    shifts: List[Shift], 
    output_dir: Union[str, Path]
) -> None:
    """Save workforce data to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save employees
    emp_data = []
    for emp in employees:
        emp_dict = emp.model_dump()
        emp_dict["skills"] = ",".join(emp_dict["skills"])
        emp_dict["availability"] = str(emp_dict["availability"])
        emp_dict["preferences"] = str(emp_dict["preferences"])
        emp_data.append(emp_dict)
    
    emp_df = pd.DataFrame(emp_data)
    emp_df.to_csv(output_dir / "employees.csv", index=False)
    
    # Save shifts
    shift_data = []
    for shift in shifts:
        shift_dict = shift.model_dump()
        shift_dict["required_skills"] = ",".join(shift_dict["required_skills"])
        shift_data.append(shift_dict)
    
    shift_df = pd.DataFrame(shift_data)
    shift_df.to_csv(output_dir / "shifts.csv", index=False)
    
    logger.info(f"Saved workforce data to {output_dir}")


def load_workforce_data(data_dir: Union[str, Path]) -> Tuple[List[Employee], List[Shift]]:
    """Load workforce data from CSV files."""
    data_dir = Path(data_dir)
    
    # Load employees
    emp_df = pd.read_csv(data_dir / "employees.csv")
    employees = []
    for _, row in emp_df.iterrows():
        emp_dict = row.to_dict()
        emp_dict["skills"] = emp_dict["skills"].split(",") if emp_dict["skills"] else []
        emp_dict["availability"] = eval(emp_dict["availability"]) if emp_dict["availability"] else {}
        emp_dict["preferences"] = eval(emp_dict["preferences"]) if emp_dict["preferences"] else {}
        employees.append(Employee(**emp_dict))
    
    # Load shifts
    shift_df = pd.read_csv(data_dir / "shifts.csv")
    shifts = []
    for _, row in shift_df.iterrows():
        shift_dict = row.to_dict()
        shift_dict["required_skills"] = shift_dict["required_skills"].split(",") if shift_dict["required_skills"] else []
        shifts.append(Shift(**shift_dict))
    
    logger.info(f"Loaded workforce data from {data_dir}")
    return employees, shifts


if __name__ == "__main__":
    # Generate and save synthetic data
    employees, shifts = generate_synthetic_workforce_data()
    
    # Save to data directory
    save_workforce_data(employees, shifts, "data/raw")
    
    print(f"Generated {len(employees)} employees and {len(shifts)} shifts")
    print("\nSample employee:")
    print(employees[0].model_dump())
    print("\nSample shift:")
    print(shifts[0].model_dump())
